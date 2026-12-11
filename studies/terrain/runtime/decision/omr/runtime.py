"""Run destinations and process budgets shared by command-line workflows."""
from contextlib import contextmanager
import math
import os
import json
from pathlib import Path


def available_workers():
    """Respect process affinity and CPU quota; avoid SMT oversubscription."""
    allowed=sorted(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else list(range(os.cpu_count() or 1))
    cores=set()
    for cpu in allowed:
        root=Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        try:cores.add(((root/"physical_package_id").read_text().strip(),(root/"core_id").read_text().strip()))
        except OSError:cores=set();break
    limit=len(cores) or max(1,len(allowed)//2)
    try:
        quota,period=Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
        if quota!="max":limit=min(limit,max(1,math.floor(int(quota)/int(period))))
    except (OSError,ValueError):pass
    return max(1,limit)


def workers(requested, pending):
    """Cap a worker request by usable cores and pending tasks.

    OMR_MAX_WORKERS overrides the detected core budget (for example on hosts
    that report SMT siblings as one core).
    """
    if requested<1:raise ValueError("Workers must be positive")
    budget=available_workers()
    override=os.environ.get("OMR_MAX_WORKERS")
    if override:budget=max(1,int(override))
    return max(1,min(requested,budget,max(1,pending)))


def destination(path, *, resume=False):
    """Reserve a new directory atomically, or explicitly reopen one to resume."""
    path=Path(path)
    if resume:
        if not path.is_dir():raise ValueError(f"Resume directory does not exist: {path}")
        return path
    path.parent.mkdir(parents=True,exist_ok=True)
    for index in range(100000):
        candidate=path if index==0 else path.with_name(f"{path.name}_{index}")
        try:candidate.mkdir();return candidate
        except FileExistsError:continue
    raise RuntimeError("No available output directory")


def output_file(path):
    """Allocate a numbered file name for exports; caller writes atomically."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    for index in range(100000):
        candidate=path if index==0 else path.with_name(f"{path.stem}_{index}{path.suffix}")
        try:
            with candidate.open("x"):pass
            return candidate
        except FileExistsError:continue
    raise RuntimeError("No available output file")


def result_file(path, default_name='report.json'):
    """Group a report in a fresh directory, including legacy file-shaped --out."""
    path=Path(path)
    folder=path.with_suffix('') if path.suffix else path
    name=path.name if path.suffix else default_name
    return destination(folder)/name


@contextmanager
def record_stream(path):
    """Append complete records after preserving a torn final write, if present."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and path.stat().st_size:
        with path.open('rb+') as raw:
            raw.seek(-1,2)
            if raw.read(1)!=b'\n':
                size=raw.tell();start=max(0,size-1024*1024);raw.seek(start);tail=raw.read()
                split=tail.rfind(b'\n')
                if split<0 and start:raw.seek(0);tail=raw.read();start=0;split=tail.rfind(b'\n')
                fragment=tail[split+1:]
                try:json.loads(fragment)
                except (json.JSONDecodeError,UnicodeDecodeError):
                    saved=output_file(path.with_name(path.name+'.interrupted_tail.txt'));saved.write_bytes(fragment)
                    raw.truncate(start+split+1)
                else:raw.seek(0,2);raw.write(b'\n')
    with path.open('a') as stream:yield stream


@contextmanager
def native_logs(directory):
    previous=os.environ.get("OMR_NATIVE_LOG_DIR")
    os.environ["OMR_NATIVE_LOG_DIR"]=str(Path(directory)/"native_logs")
    try:yield
    finally:
        if previous is None:os.environ.pop("OMR_NATIVE_LOG_DIR",None)
        else:os.environ["OMR_NATIVE_LOG_DIR"]=previous
