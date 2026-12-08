"""Profiling output, progress and spawn contracts without native simulation."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

from omr import profile_study as study
from omr.profiling import write_json


class ProfileProgressPackageTests(unittest.TestCase):
    def test_profile_run_closes_existing_progress_before_printing_report(self):
        from omr import configuration, profile_study as study
        events = []
        class Progress:
            def __init__(self, label, total, **kw):
                self.done = kw['done']; events.append(('init', total, self.done))
            def __enter__(self): events.append('open'); return self
            def __exit__(self, *exc): events.append('closed')
        def execute(plan, budget, progress):
            self.assertEqual(events[-1], 'open')
            self.assertEqual(progress.done, 0)
        def report(plan):
            self.assertEqual(events[-1], 'closed')
            return {'fixture': True}
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            plan = Path(tmp)/'study/design.json'
            study.create_plan(plan.parent, seeds=[1300008], variant='short_strip', appearance='hidden',
                cfg=configuration.load(study.ROOT/'configs/experiments/profiling_reference.json'),
                passes=2, repeats=1, horizon=10.)
            with patch.object(study, 'native_ready'), patch('omr.progress.BatchProgress', Progress), \
                 patch.object(study, '_execute', side_effect=execute), patch.object(study, 'report', side_effect=report):
                self.assertEqual(study.execute(plan), {'fixture': True})
            self.assertEqual(events[0], ('init', 4, 0))

    def test_live_progress_updates_do_not_mark_an_episode_complete(self):
        from omr.progress import BatchProgress
        stream = io.StringIO()
        bar = BatchProgress('Terrain profiles', 6, done=2, stream=stream)
        bar.update('world_000 DELIVER retained | Sim 4.5/160s | eligible 20 | RTF 8.0', advance=0)
        self.assertEqual(bar.done, 2)
        self.assertIn('ETA', stream.getvalue())
        self.assertIn('DELIVER retained', stream.getvalue())
        bar.update('goal', outcome='goal')
        self.assertEqual((bar.done, bar.goals), (3, 1))
        self.assertNotIn('\033', stream.getvalue())

    def test_results_only_zip_keeps_raw_samples_and_figures_and_omits_other_runs(self):
        from scripts import package_project as package
        with tempfile.TemporaryDirectory() as tmp, redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
            root = Path(tmp)/'repo'; run = root/'results/level1'; run.mkdir(parents=True)
            samples = run/'world_000/attempt_001/scout_00.csv'; samples.parent.mkdir(parents=True)
            samples.write_text('t_s,slip_ema\n0,0.1\n')
            (run/'design.json').write_text('{"fixture": true}')
            (run/'figure.png').write_bytes(b'fixture plot bytes')
            (root/'results/smoke').mkdir(); (root/'results/smoke/old.json').write_text('{}')
            (root/'source.py').write_text('# source excluded')
            (root/'evidence').mkdir(); (root/'evidence/large.zip').write_bytes(b'old evidence excluded')
            target = Path(tmp)/'new_results.zip'
            with patch.object(package, 'ROOT', root):
                self.assertEqual(package.main(['--results-only', '--results', str(run), '--out', str(target)]), 0)
                with self.assertRaises(SystemExit): package.main(['--results-only'])
            with zipfile.ZipFile(target) as z:
                names = set(z.namelist())
                self.assertEqual(names, {'repo/results/level1/world_000/attempt_001/scout_00.csv',
                    'repo/results/level1/design.json', 'repo/results/level1/figure.png', 'repo/archive_manifest.json'})
                self.assertEqual(z.read('repo/results/level1/world_000/attempt_001/scout_00.csv'), samples.read_bytes())
                self.assertEqual(json.loads(z.read('repo/archive_manifest.json'))['mode'], 'results_only')


class ProfileSerializationTests(unittest.TestCase):
    def test_nested_native_values_roundtrip_as_strict_json(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'outcome.json'
            write_json(path, dict(success=np.bool_(False), violations=np.int64(2),
                monitor={'nested': {'count': np.int32(4), 'scores': np.array([1., np.inf, -np.inf, np.nan])}},
                work=np.float32(2.5), coordinates=(np.float64(1), np.int64(3))))
            data = json.loads(path.read_text(), parse_constant=lambda x: self.fail(x))
            self.assertIs(data['success'], False)
            self.assertEqual(data['violations'], 2)
            self.assertEqual(data['monitor']['nested'], {'count': 4, 'scores': [1., 'inf', '-inf', 'nan']})
            self.assertEqual(data['work'], 2.5)
            self.assertEqual(data['coordinates'], [1., 3])

    def test_unsupported_value_preserves_previous_file_without_temporary_artifact(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'outcome.json'
            write_json(path, {'original': True})
            before = path.read_bytes()
            with self.assertRaises(TypeError):
                write_json(path, {'invalid': object()})
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(list(Path(directory).iterdir()), [path])

    def test_interrupted_attempt_is_not_reported_as_never_run(self):
        from omr import configuration
        from omr.profile_study import create_plan, report, ROOT
        with tempfile.TemporaryDirectory() as directory, patch('builtins.print'):
            root = Path(directory) / 'study'
            create_plan(root, seeds=[1300008], variant='short_strip', appearance='hidden',
                cfg=configuration.load(ROOT/'configs/experiments/profiling_reference.json'),
                passes=2, repeats=1, horizon=10.)
            self.assertEqual(report(root/'design.json')['native_status'], 'not_run')
            attempt = root/'world_000/attempt_001'; attempt.mkdir(parents=True)
            write_json(attempt/'error.json', {'type': 'TypeError', 'message': 'fixture serialization failure'})
            result = report(root/'design.json')
            self.assertFalse(result['complete'])
            self.assertEqual(result['completed_episodes'], 0)
            self.assertEqual(result['native_status'], 'incomplete_or_mixed')
            self.assertEqual(result['incomplete_attempts'][0]['path'], 'world_000/attempt_001')
            self.assertEqual(result['memory_benefit'], 'not_established')


def world_probe(payload):
    plan, world, deadline = payload
    path = Path(plan).parent / (world + '_probe.json')
    path.write_text(json.dumps({'world': world, 'pid': os.getpid()}))
    study._WorldProgress().update(world + ' probe completed', advance=1)
    return world


def failing_probe(payload):
    raise RuntimeError('deliberate process probe failure')


class Collector:
    def __init__(self): self.done = 0; self.errors = 0
    def update(self, detail='', outcome=None, *, advance=1):
        self.done += advance; self.errors += int(outcome == 'error')


class ProfileWorkerTests(unittest.TestCase):
    def test_spawned_jobs_write_separate_world_outputs_and_forward_progress(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'design.json';path.write_text('{}');progress = Collector()
            study._parallel_worlds(path, ['world_000','world_001','world_002'], 2,
                time.monotonic()+30, progress, worker=world_probe)
            rows = [json.loads(p.read_text()) for p in Path(tmp).glob('*_probe.json')]
            self.assertEqual({r['world'] for r in rows}, {'world_000','world_001','world_002'})
            self.assertTrue(all(r['pid'] != os.getpid() for r in rows))
            self.assertEqual(progress.done, 3)

    def test_worker_exception_is_reported_instead_of_counted_as_a_goal(self):
        with tempfile.TemporaryDirectory() as tmp:
            progress = Collector()
            with self.assertRaisesRegex(RuntimeError, 'world_000.*deliberate process probe failure'):
                study._parallel_worlds(Path(tmp)/'design.json', ['world_000'], 1,
                    time.monotonic()+30, progress, worker=failing_probe)
            self.assertEqual(progress.done, 0)
            self.assertEqual(progress.errors, 1)

    def test_expired_batch_deadline_starts_no_world(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, 'wall budget'):
                study._parallel_worlds(Path(tmp)/'design.json', ['world_000'], 2,
                    time.monotonic()-1, Collector(), worker=world_probe)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_single_world_stays_sequential_even_with_larger_worker_request(self):
        from omr import configuration
        from omr.progress import BatchProgress
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            plan = Path(tmp)/'study/design.json'
            study.create_plan(plan.parent,seeds=[1300008],variant='short_strip',appearance='hidden',
                cfg=configuration.load(study.ROOT/'configs/experiments/profiling_reference.json'),passes=2,repeats=1,horizon=10.)
            with patch.object(study,'native_ready'),patch.object(study,'_execute') as sequential, \
                 patch.object(study,'_parallel_worlds',side_effect=AssertionError('single world was parallelized')), \
                 patch.object(study,'report',return_value={'complete': True}):
                study.execute(plan,workers=8)
                self.assertEqual(sequential.call_count,1)
            receipt=json.loads((plan.parent/'execution_001.json').read_text())
            self.assertEqual(receipt['workers_used'],1)
            self.assertEqual(receipt['status'],'complete')

    def test_nonpositive_workers_are_rejected_before_any_native_launch(self):
        with self.assertRaisesRegex(ValueError,'Workers must be positive'):
            study.execute('nonexistent.json',workers=0)
