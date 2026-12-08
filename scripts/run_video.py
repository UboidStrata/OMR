#!/usr/bin/env python3
"""Stream one native mission to MP4 with camera, belief and monitoring panels.

Examples:
  .venv/bin/python scripts/run_video.py --mission 0 --out results/mission_0.mp4
  .venv/bin/python scripts/run_video.py --kind feshfesh --seed 101 --out results/demo.mp4
"""
import argparse
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from omr import calibration as c, missions, runtime
from omr.configuration import load


class FrameSink:
    """The visualizer's list-compatible sink retains no completed frames."""
    def __init__(self, writer):
        self.writer = writer
        self.count = 0

    def append(self, frame):
        self.writer.append_data(frame)
        self.count += 1


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--mission', type=int, help='One exact saved-suite index; excludes --kind and --seed')
    parser.add_argument('--case-file',help='Exact case exported by compare_stack.py design')
    parser.add_argument('--suite', default=str(missions.DEFAULT_SUITE))
    parser.add_argument('--kind', help='Procedural scenario (default feshfesh)')
    parser.add_argument('--seed', type=int, help='Procedural terrain/sensor seed (default 101)')
    parser.add_argument('--strategy', default='omr')
    parser.add_argument('--cfg-file', '--config', dest='cfg_file')
    parser.add_argument('--cfg', default='{}', help='JSON controller overrides')
    parser.add_argument('--max-time', type=float, default=160.)
    parser.add_argument('--frame-every', type=int, default=2, help='Render once per N native control ticks')
    parser.add_argument('--fps', type=float, help='Playback FPS (default 10 / frame-every for real-time playback)')
    parser.add_argument('--no-cameras', action='store_true', help='Skip camera rendering; keep map and telemetry panels')
    parser.add_argument('--out', default='results/mission.mp4')
    args = parser.parse_args(argv)
    if args.mission is not None and (args.kind is not None or args.seed is not None):
        parser.error('--mission selects an exact saved case; use --kind/--seed for a procedural case')
    if args.case_file and (args.mission is not None or args.kind is not None or args.seed is not None):
        parser.error('--case-file excludes --mission, --kind and --seed')
    if not math.isfinite(args.max_time) or args.max_time <= 0 or args.frame_every < 1:
        parser.error('max-time and frame-every must be positive')
    args.fps = 10. / args.frame_every if args.fps is None else args.fps
    if not math.isfinite(args.fps) or args.fps <= 0:
        parser.error('fps must be positive and finite')
    if Path(args.out).suffix.lower() != '.mp4':
        parser.error('--out must end in .mp4')
    return args


def main(argv=None):
    args = parse_args(argv)
    overrides = json.loads(args.cfg)
    if not isinstance(overrides, dict):
        raise ValueError('--cfg must be a JSON object')
    cfg = load(args.cfg_file, overrides=overrides)
    if args.case_file:
        from omr.stack_experiments import world
        case=c.read_json(args.case_file);terrain,physical=world(case)
        kind='feshfesh';seed=case['seed'];sensor_seed=case['sensor_seed']
    elif args.mission is not None:
        entries = missions.load_suite(args.suite)
        if not 0 <= args.mission < len(entries):
            raise ValueError(f'Mission must be in 0..{len(entries)-1}')
        entry = entries[args.mission]; case = entry['case']
        terrain, physical = c.make_world(case)
        if physical != entry['physical_sha256']:
            raise ValueError('Saved mission terrain does not match its recorded physical identity')
        kind = case['layout']['base_kind']; seed = case['layout']['seed']; sensor_seed = case['sensor_seed']
    else:
        from omr.terrain import make_terrain
        kind = args.kind or 'feshfesh'; seed = 101 if args.seed is None else args.seed
        sensor_seed = seed; case = None
        terrain = make_terrain(kind, seed); physical = c.physical_identity(terrain)
    # Optional native, plotting and encoder dependencies are loaded only for a
    # real video run, leaving --help and argument validation lightweight.
    import imageio.v2 as imageio
    from omr.runner import run_episode
    from omr.viz import VideoFrameMaker
    from omr.progress import TerminalProgress
    target = runtime.output_file(args.out)
    partial = target.with_name(target.stem + '.partial.mp4')
    record = dict(status='error', purpose='native_mission_visualization', case=case, mission_index=args.mission,
                  source=c.source_identity(), environment=c.environment(), cfg=cfg, strategy=args.strategy,
                  kind=kind, seed=seed, sensor_seed=sensor_seed, physical_sha256=physical,
                  horizon_s=args.max_time, frame_every=args.frame_every, fps=args.fps,
                  control_dt_s=.1, visualization_changes_wall_latency=True,
                  interpretation='Visualization of one mission; use profiling-off headless runs for timing comparisons')
    try:
        with runtime.native_logs(target.parent), imageio.get_writer(partial, fps=args.fps, codec='libx264', macro_block_size=2) as writer:
            sink = FrameSink(writer)
            frames = VideoFrameMaker(terrain, args.strategy, sink, with_cams=not args.no_cameras)
            result, _, _ = run_episode(kind=kind, seed=seed, strategy=args.strategy, cfg=cfg,
                                      max_time=args.max_time, terrain_override=terrain, sensor_seed=sensor_seed,
                                      frame_cb=frames, frame_every=args.frame_every,
                                      with_texture=not args.no_cameras, progress_cb=TerminalProgress('video'))
        if not sink.count:
            raise RuntimeError('Mission produced no video frames')
        partial.replace(target)
        record.update(status='complete', result=result, frames=sink.count, video=target.name)
    except BaseException as error:
        record.update(error_type=type(error).__name__, error=str(error), partial_video=partial.name if partial.exists() else None)
        if target.exists() and target.stat().st_size == 0:
            target.unlink()
        raise
    finally:
        c.write_json(target.with_suffix('.json'), record)
    print(f'Saved {target}', file=sys.stderr)
    return 0 if result['success'] else 1


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, OSError, ImportError) as error:
        print(f'ERROR: {error}', file=sys.stderr)
        raise SystemExit(2)
