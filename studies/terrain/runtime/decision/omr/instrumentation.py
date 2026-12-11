"""Opt-in synchronous, nested wall/CPU profiling; buffered export outside ticks.

Inclusive latency answers 'how long did this call wait?'; exclusive ownership
subtracts instrumented children and can be added without double counting.
Process CPU includes native worker threads and is not a critical-path latency.
"""
from contextvars import ContextVar
from functools import wraps
from contextlib import contextmanager
from collections import Counter
import json
import math
from pathlib import Path
import time
from . import actionlog as al

_ACTIVE = ContextVar("omr_episode_recorder", default=None)


def active():
    return _ACTIVE.get()


def count(name, amount=1):
    recorder = active()
    if recorder is not None:
        recorder.counters[name] += amount
        if recorder.tick is not None:
            counters = recorder.tick.setdefault("counters", {})
            counters[name] = counters.get(name, 0) + amount


@contextmanager
def paused():
    """Exclude caller work while a synchronous episode generator is suspended.

    A learner can inspect a yielded frame inside this context without charging
    its own computation to the simulated robot's open control-cycle spans.
    Nested pauses are harmless: the recorder is inactive until the outer pause
    finishes. This does not make simulator execution asynchronous.
    """
    recorder = active()
    if recorder is None:
        yield
        return
    frames = tuple(recorder.stack)
    tick_start = recorder.last_tick_start
    wall_start, cpu_start = recorder.wall_clock(), recorder.cpu_clock()
    token = _ACTIVE.set(None)
    try:
        yield
    finally:
        wall = max(0, recorder.wall_clock() - wall_start)
        cpu = max(0, recorder.cpu_clock() - cpu_start)
        _ACTIVE.reset(token)
        for frame in frames:
            frame["start"] += wall
            frame["cpu_start"] += cpu
        if tick_start is not None and recorder.last_tick_start == tick_start:
            recorder.last_tick_start += wall
        recorder.counters["profiler.paused_wall_ns"] += wall
        recorder.counters["profiler.paused_cpu_ns"] += cpu


def timer_start(name="runner.control_cycle", **tick):
    recorder = active()
    if recorder is None:
        return None
    if tick:
        recorder.tick = dict(tick, exclusive_ms={}, calls={})
    frame = recorder.begin(name)
    if tick:
        if recorder.last_tick is not None:
            interval = (frame["start"]-recorder.last_tick_start)/1e6
            recorder.last_tick["start_interval_ms"] = interval
            recorder.last_tick["between_tick_ms"] = max(0.,interval-recorder.last_tick["wall_ms"])
        recorder.last_tick_start = frame["start"]
    return frame


def timer_end(name, start, **metadata):
    recorder = active()
    if recorder is not None and start is not None:
        recorder.end(start)
        if recorder.tick is not None and name == "runner.control_cycle":
            row = recorder.tick
            row.update(metadata, start_interval_ms=None, between_tick_ms=None, wall_ms=start["wall_ns"] / 1e6,
                       cpu_ms=start["cpu_ns"] / 1e6)
            row["over_budget"] = row["wall_ms"] > row["budget_s"] * 1000
            if recorder.mode in ("ticks", "full"):
                recorder.ticks.append(row)
            recorder.last_tick = row
            recorder.tick = None


@contextmanager
def span(name):
    recorder = active()
    frame = None if recorder is None else recorder.begin(name)
    try:
        yield
    finally:
        if frame is not None:
            recorder.end(frame)


def _stats(values):
    a = sorted(values)
    def q(f):
        return a[min(len(a)-1, max(0, math.ceil(f*len(a))-1))] * 1000
    return dict(total_ms=sum(a)*1000, median_ms=q(.5), p95_ms=q(.95),
                p99_ms=q(.99), max_ms=a[-1]*1000)


class Recorder:
    def __init__(self, mode="summary", max_spans=100000, wall_clock=None, cpu_clock=None):
        if mode not in ("summary", "ticks", "full"):
            raise ValueError("profile mode must be summary, ticks or full")
        self.mode, self.max_spans = mode, max_spans
        self.wall_clock = wall_clock or time.perf_counter_ns
        self.cpu_clock = cpu_clock or time.process_time_ns
        self.origin = self.wall_clock()
        self.samples, self.exclusive, self.cpu, self.cpu_exclusive = {}, {}, {}, {}
        self.stack, self.ticks, self.spans = [], [], []
        self.counters = Counter()
        self.tick = None
        self.last_tick = self.last_tick_start = None

    def begin(self, name):
        frame = dict(name=name, start=self.wall_clock(), cpu_start=self.cpu_clock(),
                     child_wall=0, child_cpu=0, depth=len(self.stack))
        self.stack.append(frame)
        return frame

    def end(self, frame):
        wall_end, cpu_end = self.wall_clock(), self.cpu_clock()
        if not self.stack or self.stack[-1] is not frame:
            raise RuntimeError("Profiler spans must close in stack order")
        self.stack.pop()
        wall = max(0, wall_end-frame["start"])
        cpu = max(0, cpu_end-frame["cpu_start"])
        own = max(0, wall-frame["child_wall"])
        own_cpu = max(0, cpu-frame["child_cpu"])
        name = frame["name"]
        for collection, value in ((self.samples,wall), (self.exclusive,own),
                                  (self.cpu,cpu), (self.cpu_exclusive,own_cpu)):
            collection.setdefault(name, []).append(value/1e9)
        if self.stack:
            self.stack[-1]["child_wall"] += wall
            self.stack[-1]["child_cpu"] += cpu
        if self.tick is not None:
            self.tick["exclusive_ms"][name] = self.tick["exclusive_ms"].get(name,0) + own/1e6
            self.tick["calls"][name] = self.tick["calls"].get(name,0)+1
        frame.update(wall_ns=wall,cpu_ns=cpu)
        if self.mode == "full":
            if len(self.spans) < self.max_spans:
                self.spans.append(dict(name=name,cat=name.split(".")[0],ph="X",pid=1,tid=1,
                    ts=(frame["start"]-self.origin)/1000,dur=wall/1000,
                    args=dict(cpu_ms=cpu/1e6,exclusive_ms=own/1e6,depth=frame["depth"],
                              tick=None if self.tick is None else self.tick["tick"])))
            else:
                self.counters["profiler.spans_dropped"] += 1

    def add(self, name, duration):
        # Compatibility with external flat users. Not used for nested spans.
        self.samples.setdefault(name, []).append(duration)
        self.exclusive.setdefault(name, []).append(duration)
        self.cpu.setdefault(name, []).append(0)
        self.cpu_exclusive.setdefault(name, []).append(0)

    def summary(self):
        return {name:dict(calls=len(values), **_stats(values),
                         exclusive=_stats(self.exclusive[name]), cpu=_stats(self.cpu[name]),
                         exclusive_cpu=_stats(self.cpu_exclusive[name]),
                         timing="inclusive wall duration; exclusive subtracts instrumented children")
                for name,values in sorted(self.samples.items())}

    def export(self, prefix, metadata=None):
        if self.stack:
            raise RuntimeError("Cannot export with unclosed spans")
        prefix = Path(prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        def write(suffix, payload, jsonl=False):
            target = Path(str(prefix)+suffix)
            temporary = Path(str(target)+".tmp")
            with temporary.open("w") as stream:
                if jsonl:
                    for row in payload: stream.write(json.dumps(row,allow_nan=False)+"\n")
                else: json.dump(payload,stream,indent=2,allow_nan=False)
            temporary.replace(target)
            return target.name
        tick_file = write("_ticks.jsonl",self.ticks,True) if self.mode in ("ticks","full") else None
        span_file = write("_spans.json",dict(traceEvents=self.spans,displayTimeUnit="ms")) if self.mode=="full" else None
        report = dict(schema=2,mode=self.mode,timing_model="synchronous fixed-step simulation",
            clocks={name:dict(resolution=time.get_clock_info(name).resolution,
                              monotonic=time.get_clock_info(name).monotonic)
                    for name in ("perf_counter","process_time")},
            cpu_note="Process CPU includes all threads. It can exceed wall time and is not per-core utilization.",
            observer_effect="Instrumentation changes measured latency. Benchmark independently with profiling off.",
            metadata=dict(metadata or {}),spans_limit=self.max_spans,
            counters=dict(self.counters),summary=self.summary(),ticks_file=tick_file,spans_file=span_file,
            export_before_manifest_wall_s=time.perf_counter()-started,
            tick_count=len(self.ticks))
        write("_profile.json",report)
        return report


@contextmanager
def recording(recorder):
    token = _ACTIVE.set(recorder)
    try:
        yield recorder
    finally:
        _ACTIVE.reset(token)


def timed(name):
    def decorate(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            recorder, log = active(), al.get_logger()
            if recorder is None and log is None:
                return fn(*args, **kwargs)
            with span(name):
                if log is None:
                    return fn(*args, **kwargs)
                prefix=name.split(".",1)[0]
                component={"sensor":"perception","simulator":"sim","mobility":"safety",
                           "viz":"render"}.get(prefix,prefix)
                with log.span(name,component):
                    return fn(*args, **kwargs)
        return wrapper
    return decorate
