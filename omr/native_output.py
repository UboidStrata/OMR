"""Capture native import/URDF chatter; retain unknown output and raw logs.

FD redirection is process-wide. Simulation episodes must run synchronously
within separate processes, never concurrently in threads.
"""
from contextlib import contextmanager
import ctypes
import multiprocessing
import os
from pathlib import Path
import re
import sys
import tempfile

_announced = False


def banner():
    global _announced
    # Spawned workers have independent module globals. Only the command owner
    # may announce; otherwise every worker prints over the parent's progress.
    if multiprocessing.current_process().name != "MainProcess": return
    if _announced or os.environ.get("OMR_NATIVE_NOTICE") == "1": return
    _announced = True
    if os.environ.get("OMR_NATIVE_OUTPUT", "compact") == "full": return
    print("Bullet startup: bundled Husky links omit inertia; Bullet's existing defaults "
          "and fixed-link merging are retained. Repeated startup notices go to native_logs/. "
          "Complete startup output is archived. Runtime stderr stays live. "
          "OMR_NATIVE_OUTPUT=full shows raw output.", file=sys.stderr, flush=True)


def _flush():
    for stream in (sys.stdout, sys.stderr):
        try: stream.flush()
        except (OSError, ValueError): pass
    try: ctypes.CDLL(None).fflush(None)
    except (AttributeError, OSError): pass


def unexpected(text):
    value = re.sub(r"b3Warning\[[^\]]+\]:\s*", "", text)
    value = re.sub(r"No inertial data for link, using mass=1, localinertiadiagonal = 1,1,1, "
                   r"identity local inertial frame\s*[A-Za-z0-9_./:-]+", "", value)
    lines = []
    for line in value.splitlines():
        word = line.strip()
        if not word: continue
        if re.fullmatch(r"pybullet build time: .+", word): continue
        if re.fullmatch(r"processing [A-Za-z0-9_./:-]+", word): continue
        if re.fullmatch(r"(?:merge|relink) [A-Za-z0-9_./:-]+ (?:into|from) "
                        r"[A-Za-z0-9_./:-]+(?: to [A-Za-z0-9_./:-]+)?!", word): continue
        lines.append(line)
    return "\n".join(lines)


@contextmanager
def startup_output(label):
    if os.environ.get("OMR_NATIVE_OUTPUT", "compact") == "full":
        yield
        return
    banner()
    _flush()
    saved = []
    failed = False
    with tempfile.TemporaryFile(mode="w+b") as capture:
        try:
            for fd in (1, 2): saved.append((fd,os.dup(fd)))
            for fd, _ in saved: os.dup2(capture.fileno(), fd)
            try: yield
            except BaseException:
                failed = True
                raise
        finally:
            _flush()
            for fd, original in saved:
                os.dup2(original, fd)
                os.close(original)
            capture.seek(0)
            raw = capture.read().decode("utf-8", errors="replace")
            if raw:
                directory = Path(os.environ.get("OMR_NATIVE_LOG_DIR", "results/native_logs"))
                try:
                    directory.mkdir(parents=True, exist_ok=True)
                    with (directory / f"native_{os.getpid()}.log").open("a") as stream:
                        stream.write(f"\n--- {label} ---\n{raw}\n")
                except OSError as error:
                    print(f"Could not retain native startup log: {error}", file=sys.stderr)
                remaining = raw if failed or re.search(r"b3Error|FATAL",raw,re.I) else ""
                if remaining.strip(): print(f"Bullet {label}:\n{remaining}", file=sys.stderr, flush=True)


@contextmanager
def episode_output():
    """Archive native stdout until teardown, including delayed C++ flushes.

    Each simulation is synchronous and process isolated. Python progress uses
    stderr, which stays live. Do not use for concurrent simulations in threads.
    Raw mode bypasses redirection. Fatal output and exception output is replayed.
    """
    if os.environ.get("OMR_NATIVE_OUTPUT", "compact") == "full":
        yield
        return
    banner()
    _flush()
    original = os.dup(1)
    failed = False
    with tempfile.TemporaryFile(mode="w+b") as capture:
        try:
            os.dup2(capture.fileno(), 1)
            try: yield
            except BaseException:
                failed = True
                raise
        finally:
            _flush()
            os.dup2(original, 1)
            os.close(original)
            capture.seek(0)
            raw = capture.read().decode("utf-8",errors="replace")
            if raw:
                directory=Path(os.environ.get("OMR_NATIVE_LOG_DIR","results/native_logs"))
                try:
                    directory.mkdir(parents=True,exist_ok=True)
                    with (directory/f"native_{os.getpid()}.log").open("a") as stream:
                        stream.write("\n--- episode stdout (including delayed flushes) ---\n"+raw+"\n")
                except OSError as error:
                    print(f"Native log failed: {error}\n{raw}",file=sys.stderr,flush=True)
                if failed or re.search(r"b3Error|FATAL|Segmentation fault",raw,re.I):
                    print(raw,file=sys.stderr,flush=True)


def capture_episode(fn):
    from functools import wraps
    @wraps(fn)
    def wrapped(*args,**kwargs):
        with episode_output():
            return fn(*args,**kwargs)
    return wrapped
