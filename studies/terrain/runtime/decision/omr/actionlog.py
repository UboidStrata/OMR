"""Chronological action log writer for OMR (schema v1).

The binding schema is docs/specs/actionlog_schema_v1.md. In short:

* One JSON object per line (JSON Lines, UTF-8).
* Records are written in the order they happen inside the single Python
  thread, so line order is the true chronological order.
* Every record carries v, seq, run, t, k, wall_ms, phase, comp, ev, lvl, d.
* NaN and infinity are written as the strings "nan", "inf" and "-inf".
* Lines are buffered and flushed every `flush_every` records and at run end.

Deferred records. Some records are known to start at one moment but their
payload is only complete later. A profiling span is the main case: its
position is the call entry, its duration is known at the exit. The writer
reserves a buffer slot (with its seq, t, k and wall_ms) when the record
starts and fills the payload in later. Line order and seq order therefore
always agree, and a span sits before the records produced inside it, so
`parent_seq` always points to an earlier line. A slot that is still open
holds back the flush, so keep reservations short (one call or one tick).

Nothing in this module raises into the code that calls it. An internal
problem is written once to the log as a "logger_error" record and is then
ignored. Only the standard library is used, and the code runs on Python 3.8+.
"""

import contextlib
import hashlib
import json
import math
import os
import time
import uuid

SCHEMA_VERSION = 1
LEVELS = ("E", "T", "P")
PHASES = ("init", "tick", "end")
COMPONENTS = ("runner", "sim", "perception", "mapping", "monitor", "supervisor",
              "planner", "tracker", "safety", "evaluator", "render", "profile")

# The active log. Hooks call get_logger() so they never need a direct reference.
_ACTIVE = None


def set_logger(log):
    """Make `log` the active ActionLog (pass None to switch logging off)."""
    global _ACTIVE
    _ACTIVE = log
    return log


def get_logger():
    """Return the active ActionLog, or None when no log is active."""
    return _ACTIVE


# ---------------------------------------------------------------------------
# Value cleaning
# ---------------------------------------------------------------------------

def encode_float(x):
    """Return a float unchanged, or "nan" / "inf" / "-inf" for special values."""
    if math.isnan(x):
        return "nan"
    if math.isinf(x):
        return "inf" if x > 0 else "-inf"
    return x


def to_jsonable(value, _depth=0):
    """Turn `value` into plain JSON types.

    Dicts, lists, tuples and sets are converted item by item. NumPy scalars
    and arrays are converted through their tolist() method, so NumPy is not
    imported here. Anything else becomes a short repr string.
    """
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return encode_float(value)
    if _depth > 12:
        return repr(value)[:200]
    if isinstance(value, dict):
        return {str(k): to_jsonable(v, _depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v, _depth + 1) for v in value]
    if isinstance(value, (set, frozenset)):
        items = list(value)
        with contextlib.suppress(TypeError):
            items.sort()
        return [to_jsonable(v, _depth + 1) for v in items]
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        try:
            return to_jsonable(tolist(), _depth + 1)
        except Exception:
            pass
    return repr(value)[:200]


def stable_hash(obj, n=16):
    """Short SHA-256 of a JSON-able object with sorted keys (None stays None)."""
    if obj is None:
        return None
    text = json.dumps(to_jsonable(obj), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:n]


def code_sha256(package_dir, exclude=("actionlog.py", "trace_hooks.py")):
    """SHA-256 over every .py file of a package directory, or None.

    Files are read in sorted order and each name is hashed with its bytes,
    so the value changes when any source file changes. The logging files
    themselves are excluded by default, so the hash describes the core code.
    """
    try:
        names = sorted(n for n in os.listdir(package_dir)
                       if n.endswith(".py") and n not in (exclude or ()))
        if not names:
            return None
        h = hashlib.sha256()
        for name in names:
            h.update(name.encode("utf-8"))
            with open(os.path.join(package_dir, name), "rb") as fh:
                h.update(fh.read())
        return h.hexdigest()
    except Exception:
        return None


def _python_version():
    # The os module holds a reference to sys, which saves one more import.
    sys_mod = getattr(os, "sys", None)
    return sys_mod.version.split()[0] if sys_mod is not None else None


def run_start_payload(meta):
    """Fill in every run_start key the schema requires, keeping given values."""
    d = dict(meta or {})
    cfg = d.get("cfg")
    d["cfg"] = {} if cfg is None else cfg
    d.setdefault("scenario", None)
    d.setdefault("seed", None)
    d.setdefault("strategy", None)
    d.setdefault("cfg_hash", stable_hash(d["cfg"]))
    d.setdefault("profile", None)
    d.setdefault("profile_hash", None)
    d.setdefault("source", "omr")
    d.setdefault("code_sha256", None)
    d.setdefault("python", _python_version())
    d.setdefault("versions", {})
    return d


# ---------------------------------------------------------------------------
# Deferred records and spans
# ---------------------------------------------------------------------------

class Pending(object):
    """A reserved record. Fill it with ActionLog.fill(handle, **payload)."""

    __slots__ = ("rec", "slot", "open")

    def __init__(self, rec, slot):
        self.rec = rec
        self.slot = slot
        self.open = True

    @property
    def seq(self):
        return self.rec["seq"]


class _Span(object):
    """Context manager for one timed call. It never swallows exceptions."""

    __slots__ = ("log", "fn", "comp", "handle", "t0")

    def __init__(self, log, fn, comp):
        self.log = log
        self.fn = fn
        self.comp = comp
        self.handle = None
        self.t0 = 0.0

    def __enter__(self):
        self.log._span_open(self)
        return self

    def __exit__(self, exc_type, exc, tb):
        self.log._span_close(self)
        return False


class _NullSpan(object):
    """Stand-in span used when no log is active."""

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


# ---------------------------------------------------------------------------
# The writer
# ---------------------------------------------------------------------------

class ActionLog(object):
    """Buffered JSON Lines writer for one episode.

    path        output file, usually <scenario>_<seed>_<strategy>_<runid>.actionlog.jsonl
    run_meta    run_start payload (scenario, seed, strategy, cfg, source, ...).
                An optional "run" key sets the run id, otherwise a short hex id is made.
    levels      which levels to keep, any of "E", "T", "P". run_start and run_end
                are always written.
    flush_every write to disk after this many new records, and at close
    """

    def __init__(self, path, run_meta=None, levels=LEVELS, flush_every=200):
        self.path = str(path)
        self.levels = frozenset(levels or ())
        self.flush_every = max(1, int(flush_every))
        meta = dict(run_meta or {})
        self.run = str(meta.pop("run", "") or uuid.uuid4().hex[:8])
        self.seq = 0
        self.t = 0.0
        self.k = None
        self.phase = "init"
        self.closed = False
        self.n_records = 0
        self.n_errors = 0
        self._buf = []          # serialized lines, or None for an open reserved slot
        self._base = 0          # absolute buffer index of self._buf[0]
        self._pending = []      # open reservations, oldest first
        self._since_flush = 0
        self._stack = []        # open spans, innermost last
        self._errors = set()
        self._in_error = False
        self._t0 = time.perf_counter()
        self._fh = None
        try:
            folder = os.path.dirname(os.path.abspath(self.path))
            os.makedirs(folder, exist_ok=True)
            self._fh = open(self.path, "w", encoding="utf-8", newline="\n")
        except Exception as exc:
            self._error("open", exc)
        self.record("run_start", "runner", run_start_payload(meta), lvl="E", t=0.0, phase="init")

    # -- clock -------------------------------------------------------------

    def set_clock(self, t, k=None, phase=None):
        """Set the simulation clock used by later records.

        t      simulation time in seconds (the pre-step time of tick k)
        k      control tick index, or None during startup and at run end
        phase  "init", "tick" or "end". When omitted it is "tick" if k is set.
        """
        try:
            self.t = float(t)
            self.k = None if k is None else int(k)
            self.phase = phase or ("tick" if k is not None else self.phase)
        except Exception as exc:
            self._error("set_clock", exc)

    def wall_ms(self):
        """Milliseconds since run_start on the profiling clock."""
        return (time.perf_counter() - self._t0) * 1000.0

    def wants(self, lvl):
        """True when records of this level are kept (lets callers skip work)."""
        return (not self.closed) and lvl in self.levels

    # -- records -----------------------------------------------------------

    def event(self, ev, comp, lvl="E", t=None, k=None, phase=None, **payload):
        """Write one record and return its seq (None when it was skipped).

        t, k and phase default to the current clock. Payload keys go into d.
        A key that is a Python keyword, such as "from", can be passed with
        **{"from": value}.
        """
        return self.record(ev, comp, payload, lvl=lvl, t=t, k=k, phase=phase)

    def record(self, ev, comp, d=None, lvl="E", t=None, k=None, phase=None):
        """Same as event() but takes the payload as one dict."""
        if self.closed:
            return None
        if lvl not in self.levels and ev not in ("run_start", "run_end"):
            return None
        try:
            rec = self._make(ev, comp, lvl, d, t, k, phase)
            self._push(self._dump(rec))
            return rec["seq"]
        except Exception as exc:
            self._error("record:%s" % ev, exc)
            return None

    def reserve(self, ev, comp, lvl="E", t=None, k=None, phase=None, **payload):
        """Reserve a record now and fill its payload later with fill().

        Returns a handle, or None when the level is not kept. The record keeps
        the seq, clock and wall_ms of this moment.
        """
        if self.closed or lvl not in self.levels:
            return None
        try:
            rec = self._make(ev, comp, lvl, payload, t, k, phase)
            handle = Pending(rec, self._base + len(self._buf))
            self._buf.append(None)
            self._pending.append(handle)
            self.n_records += 1
            self._since_flush += 1
            return handle
        except Exception as exc:
            self._error("reserve:%s" % ev, exc)
            return None

    def fill(self, handle, **payload):
        """Complete a reserved record. Extra keys are merged into its d."""
        if handle is None or not handle.open:
            return None
        try:
            handle.open = False
            if payload:
                handle.rec["d"].update(to_jsonable(payload))
            self._buf[handle.slot - self._base] = self._dump(handle.rec)
            self._pending.remove(handle)
            if self._since_flush >= self.flush_every:
                self.flush()
            return handle.rec["seq"]
        except Exception as exc:
            self._error("fill:%s" % handle.rec.get("ev"), exc)
            return None

    def _make(self, ev, comp, lvl, d, t, k, phase):
        phase = phase or self.phase
        if k is None and phase == "tick":
            k = self.k
        seq = self.seq
        self.seq += 1
        return {
            "v": SCHEMA_VERSION,
            "seq": seq,
            "run": self.run,
            "t": encode_float(float(self.t if t is None else t)),
            "k": None if (k is None or phase != "tick") else int(k),
            "wall_ms": round(self.wall_ms(), 3),
            "phase": phase,
            "comp": comp,
            "ev": ev,
            "lvl": lvl,
            "d": to_jsonable(d if d is not None else {}),
        }

    @staticmethod
    def _dump(rec):
        try:
            return json.dumps(rec, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        except ValueError:
            # A special float slipped past cleaning. Clean the whole record again.
            return json.dumps(to_jsonable(rec), ensure_ascii=False, separators=(",", ":"))

    def _push(self, line):
        self._buf.append(line)
        self.n_records += 1
        self._since_flush += 1
        if self._since_flush >= self.flush_every:
            self.flush()

    # -- spans -------------------------------------------------------------

    def span(self, fn_name, comp):
        """Context manager that writes one lvl "P" span record.

        The record holds fn, dur_ms, depth (number of enclosing spans) and
        parent_seq (seq of the enclosing span, or None). Exceptions pass
        through unchanged and the span still records its duration.
        """
        return _Span(self, fn_name, comp)

    def traced(self, comp, name=None):
        """Decorator that wraps a function in span(name or qualified name, comp)."""
        def decorate(fn):
            fn_name = name or _qualname(fn)
            log = self

            def wrapper(*args, **kwargs):
                with log.span(fn_name, comp):
                    return fn(*args, **kwargs)

            return _copy_meta(wrapper, fn)
        return decorate

    def _span_open(self, sp):
        if self.closed or "P" not in self.levels:
            return
        try:
            parent = self._stack[-1].handle.seq if self._stack else None
            sp.handle = self.reserve("span", sp.comp, "P", fn=sp.fn, dur_ms=None,
                                     depth=len(self._stack), parent_seq=parent)
            if sp.handle is not None:
                self._stack.append(sp)
                sp.t0 = time.perf_counter()
        except Exception as exc:
            self._error("span_open", exc)

    def _span_close(self, sp):
        if sp.handle is None or not sp.handle.open:
            return
        try:
            dur = (time.perf_counter() - sp.t0) * 1000.0
            if self._stack and self._stack[-1] is sp:
                self._stack.pop()
            elif sp in self._stack:
                self._stack.remove(sp)
            self.fill(sp.handle, dur_ms=round(dur, 4))
        except Exception as exc:
            self._error("span_close", exc)

    # -- output ------------------------------------------------------------

    def flush(self):
        """Write every finished line up to the first open reserved slot."""
        try:
            n = 0
            for item in self._buf:
                if item is None:
                    break
                n += 1
            if n:
                if self._fh is not None:
                    self._fh.write("\n".join(self._buf[:n]) + "\n")
                    self._fh.flush()
                del self._buf[:n]
                self._base += n
            # Count what is still held back so the next attempt waits for new records.
            self._since_flush = len(self._buf)
        except Exception as exc:
            self._error("flush", exc)

    def close(self, **run_end_payload):
        """Fill open records, write run_end, flush and close the file.

        Payload keys go into the run_end record (success, failure, time,
        distance, n_replans, n_reverts, n_alarms, n_recoveries, hazard_time,
        violations, wall_s). wall_s defaults to the writer's own wall time.
        """
        if self.closed:
            return
        try:
            while self._stack:
                self._span_close(self._stack[-1])
            for handle in list(self._pending):
                self.fill(handle, incomplete=True)
            d = dict(run_end_payload)
            d.setdefault("wall_s", round(self.wall_ms() / 1000.0, 3))
            t_end = d.get("time")
            if not isinstance(t_end, (int, float)) or isinstance(t_end, bool):
                t_end = self.t
            self.phase = "end"
            self.k = None
            self._push(self._dump(self._make("run_end", "runner", "E", d, t_end, None, "end")))
        except Exception as exc:
            self._error("close", exc)
        self.flush()
        self.closed = True
        if self._fh is not None:
            with contextlib.suppress(Exception):
                self._fh.close()
        if get_logger() is self:
            set_logger(None)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    # -- internal errors ---------------------------------------------------

    def _error(self, where, exc):
        """Record an internal problem once per (place, error type). Never raises."""
        self.n_errors += 1
        key = (where, type(exc).__name__)
        if key in self._errors or self._in_error:
            return
        self._errors.add(key)
        self._in_error = True
        try:
            if not self.closed and self._fh is not None:
                rec = self._make("logger_error", "runner", "E",
                                 {"where": where, "error": repr(exc)[:300]}, None, None, None)
                self._push(self._dump(rec))
        except Exception:
            pass
        finally:
            self._in_error = False


# ---------------------------------------------------------------------------
# Helpers for explicit instrumentation (they do nothing when no log is active)
# ---------------------------------------------------------------------------

def span(fn_name, comp):
    """span() on the active log, or a do-nothing context when there is none."""
    log = _ACTIVE
    if log is None or log.closed:
        return _NullSpan()
    return log.span(fn_name, comp)


def traced(comp, name=None):
    """Decorator that times every call on whichever log is active at call time."""
    def decorate(fn):
        fn_name = name or _qualname(fn)

        def wrapper(*args, **kwargs):
            log = _ACTIVE
            if log is None or log.closed:
                return fn(*args, **kwargs)
            with log.span(fn_name, comp):
                return fn(*args, **kwargs)

        return _copy_meta(wrapper, fn)
    return decorate


def event(ev, comp, lvl="E", **payload):
    """event() on the active log. Returns None when no log is active."""
    log = _ACTIVE
    if log is None:
        return None
    return log.event(ev, comp, lvl=lvl, **payload)


def _qualname(fn):
    mod = getattr(fn, "__module__", None) or ""
    name = getattr(fn, "__qualname__", None) or getattr(fn, "__name__", "fn")
    return mod + "." + name if mod else name


def _copy_meta(wrapper, fn):
    for attr in ("__module__", "__name__", "__qualname__", "__doc__"):
        with contextlib.suppress(Exception):
            setattr(wrapper, attr, getattr(fn, attr))
    wrapper.__wrapped__ = fn
    return wrapper
