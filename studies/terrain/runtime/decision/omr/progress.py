"""Parent-owned progress with measured throughput and approximate ETA."""
import multiprocessing
import os
import shutil
import sys
import threading
import time


def duration(seconds):
    if seconds is None: return "estimating"
    seconds = max(0, int(seconds))
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:d}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:d}:{seconds:02d}"


class BatchProgress:
    def __init__(self, label, total, *, done=0, workers=1, interval=2.0, stream=None, quiet=False):
        self.label, self.total, self.done = label, total, done
        self.initial = done
        self.workers, self.interval, self.quiet = workers, interval, quiet
        self.stream = stream or sys.stderr
        self.tty = self.stream.isatty() and os.environ.get("OMR_PROGRESS", "auto") != "plain"
        self.started = time.perf_counter()
        self.last = 0.0
        self.detail = "starting"
        self.goals = self.failures = self.errors = 0
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.drawn = False

    def line(self):
        elapsed = time.perf_counter() - self.started
        fresh = self.done - self.initial
        left = max(0, self.total - self.done)
        eta = elapsed * left / fresh if fresh else (0 if left == 0 else None)
        pct = 100 * self.done / self.total if self.total else 100
        count = min(20, int(pct / 5))
        bar = "=" * count + " " * (20 - count)
        return (f"{self.label} [{bar}] {pct:5.1f}% {self.done}/{self.total} "
                f"left={left} workers={self.workers} elapsed={duration(elapsed)} ETA~{duration(eta)} "
                f"new goal/fail/error={self.goals}/{self.failures}/{self.errors} | {self.detail}")

    def render(self, force=False):
        if self.quiet: return
        with self.lock:
            now = time.perf_counter()
            period = self.interval if self.tty else max(10, self.interval)
            if not force and now - self.last < period: return
            self.last = now
            if self.tty:
                elapsed=now-self.started;fresh=self.done-self.initial
                left=max(0,self.total-self.done)
                eta=elapsed*left/fresh if fresh else (0 if not left else None)
                pct=100*self.done/self.total if self.total else 100
                fill=min(12,int(pct*12/100))
                lines=[f"{self.label} [{'='*fill}{' '*(12-fill)}] {pct:5.1f}%  {self.done}/{self.total} done  {left} left",
                       f"Elapsed {duration(elapsed)}  ETA ~{duration(eta)}  Workers {self.workers}  Goal/fail/error {self.goals}/{self.failures}/{self.errors}",
                       self.detail]
                width=max(30,shutil.get_terminal_size((120,24)).columns-1)
                content='\n'.join(line[:width] for line in lines)
                print(('\r\033[2A\r\033[J' if self.drawn else '')+content,end='',file=self.stream,flush=True)
                self.drawn=True
            else:
                print(self.line(),file=self.stream,flush=True)

    def update(self, detail="", outcome=None, *, advance=1):
        with self.lock:
            self.done += advance
            self.detail = detail
            if outcome == "goal": self.goals += 1
            elif outcome == "error": self.errors += 1
            elif outcome: self.failures += 1
        self.render()

    def __enter__(self):
        self.render(True)
        def heartbeat():
            while not self.stop.wait(min(2, max(.1, self.interval))): self.render()
        self.thread = threading.Thread(target=heartbeat, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()
        if exc[0]: self.detail = "interrupted or failed; completed outputs retained"
        self.render(True)
        if self.tty and not self.quiet: print(file=self.stream, flush=True)


class TerminalProgress:
    def __init__(self, label="episode", quiet=False):
        self.label = label
        self.quiet = quiet or (multiprocessing.current_process().name != "MainProcess"
                               and os.environ.get("OMR_WORKER_PROGRESS") != "full")
        self.tty = sys.stderr.isatty() and os.environ.get("OMR_PROGRESS", "auto") != "plain"
        self.drawn = False

    def __call__(self, state):
        if self.quiet: return
        sim_s, horizon = state["simulation_s"], state["horizon_s"]
        fraction = min(1.,max(0.,sim_s/max(horizon,1e-9)))
        done = state["stage"] == "done"
        fill = min(16,int(16*fraction))
        remaining = max(0.,horizon-sim_s)
        eta = remaining/max(state["real_time_factor"],1e-9) if sim_s > 0 else None
        outcome = (" GOAL" if state.get("success") else " FAIL:"+str(state.get("failure"))) if done else ""
        line = (f"{self.label} [{'='*fill}{' '*(16-fill)}] {100*fraction:5.1f}% of horizon "
                f"sim={sim_s:.1f}/{horizon:.0f}s left={remaining:.1f}s "
                f"elapsed={duration(state['wall_s'])} horizon ETA~{duration(eta)} "
                f"RTF={state['real_time_factor']:.2f} | {state['stage']} "
                f"{state.get('mobility_state','initializing')}"+outcome)
        if self.tty:
            width=max(30,shutil.get_terminal_size((120,24)).columns-1)
            lines=[f"{self.label}{outcome} [{'='*fill}{' '*(16-fill)}] {100*fraction:5.1f}% of horizon",
                   f"Sim {sim_s:.1f}/{horizon:.0f}s  Left {remaining:.1f}s  Elapsed {duration(state['wall_s'])}  Horizon ETA ~{duration(eta)}  RTF {state['real_time_factor']:.2f}",
                   f"Now: {state['stage']}  Mobility: {state.get('mobility_state','initializing')}"]
            prefix='\r\033[2A\r\033[J' if self.drawn else ''
            print(prefix+'\n'.join(item[:width] for item in lines),end="\n" if done else "",file=sys.stderr,flush=True)
            self.drawn=True
        else: print(line,file=sys.stderr,flush=True)
