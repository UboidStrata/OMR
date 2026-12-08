#!/usr/bin/env python3
"""Package source and research records without environments or caches."""
import argparse
import gzip
from collections import Counter
import json
from pathlib import Path
import sys
import zipfile
from datetime import datetime
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from omr.runtime import output_file
from omr.progress import BatchProgress

EXCLUDED={'.git','.venv','__pycache__','.pytest_cache','.mypy_cache','.ruff_cache','node_modules','packages','native_logs'}
MEDIA={'.png','.svg','.pdf','.mp4','.gif','.avi','.mov'}
MODELS={'.zip','.pkl','.pickle','.pt','.pth','.onnx','.npz','.npy'}


def evidence_file(path, jobs):
    """Match a complete job key, not a substring of an unrelated filename."""
    return any(job in path.parts or path.name==job or path.name.startswith((job+'.',job+'_')) for job in jobs)


def review_reason(path, evidence_jobs=(), source=None):
    """Exclude bulky reproducible artifacts, never outcome/error JSONL ledgers.

    The filter applies only inside results. Unknown JSON/JSONL streams remain
    included so a future bookkeeping format is not silently discarded.
    """
    if evidence_file(path,evidence_jobs):return None
    if path.name.endswith(('_terminal.npz','_first_critical.npz')):return None
    if path.suffix.lower() in MODELS:return 'model_or_embedded_archive'
    if path.suffix.lower() in MEDIA:return 'rendered_media'
    name=path.name.removesuffix('.gz')
    if name.endswith('.actionlog.jsonl'):
        return None if source is not None and event_only(source) else 'action_log'
    if name.endswith('_spans.json'):return 'span_profile'
    if name.endswith('_ticks.jsonl'):return 'tick_profile'
    if name.endswith('_trace.jsonl') or ('traces' in path.parts and name.endswith(('.jsonl','.json'))):
        return 'diagnostic_trace'
    return None


def event_only(path):
    """Retain valid E-only streams; inspect every record, never infer from size."""
    opener=gzip.open if path.suffix=='.gz' else open
    try:
        found=False
        with opener(path,'rt',encoding='utf-8') as stream:
            for line in stream:
                if not line.strip():continue
                record=json.loads(line)
                if not isinstance(record,dict) or record.get('lvl')!='E':return False
                found=True
        return found
    except (OSError,ValueError):return False

def selected(root, *, source_only=False,include_replay=False,include_media=False,
             review=False,results=(),evidence_jobs=(),excluded=None,results_only=False):
    files=[]
    for p in root.rglob('*'):
        if not p.is_file() or p.is_symlink():continue
        rel=p.relative_to(root)
        if results_only and rel.parts[0]!='results':continue
        if any(part in EXCLUDED or (part.startswith('.venv') or part.startswith('.pending_')) for part in rel.parts):continue
        if p.suffix in ('.pyc','.pyo','.tmp') or p.name in ('.run.lock',):continue
        if source_only and rel.parts[0]=='results':continue
        if rel.parts[0]=='results':
            if results and not any(p.is_relative_to(folder) for folder in results):continue
            reason=review_reason(rel,evidence_jobs,source=p) if review else None
            if reason:
                if excluded is not None:excluded.append(dict(path=str(rel),bytes=p.stat().st_size,reason=reason))
                continue
        evidence_override=review and evidence_file(rel,evidence_jobs)
        if not include_replay and not evidence_override and p.suffix in ('.pkl','.pickle'):continue
        if not include_media and not evidence_override and p.suffix.lower() in ('.mp4','.gif','.avi','.mov'):continue
        files.append(p)
    return sorted(files)

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',default=str(ROOT/'packages'/f'{ROOT.name}_{datetime.now():%Y%m%d_%H%M}.zip'))
    p.add_argument('--source-only',action='store_true')
    p.add_argument('--include-replay',action='store_true',help='Include potentially large replay pickle files')
    p.add_argument('--include-media',action='store_true',help='Include generated video/GIF files')
    p.add_argument('--review',action='store_true',help='Keep source/outcomes/configs/reports; omit bulk result streams/models/rendered media')
    p.add_argument('--results',nargs='+',default=[],metavar='DIR',help='Include only these result folders plus repository source')
    p.add_argument('--results-only',action='store_true',help='With --results, omit repository source and historical evidence; keep selected result folders')
    p.add_argument('--evidence-job',nargs='+',default=[],metavar='JOB_KEY',help='With --review, retain detailed streams for these exact job keys')
    a=p.parse_args(argv)
    if a.source_only and a.results:p.error('--source-only and --results are mutually exclusive')
    if a.results_only and (not a.results or a.source_only):p.error('--results-only requires --results and cannot use --source-only')
    if a.evidence_job and not a.review:p.error('--evidence-job requires --review')
    if a.review and (a.include_media or a.include_replay):p.error('Use a full archive for --include-media/--include-replay, or --review for compact analysis')
    folders=[Path(x).expanduser().resolve() for x in a.results]
    if any(not folder.is_dir() or not folder.is_relative_to(ROOT/'results') for folder in folders):
        p.error('--results requires existing folders beneath this repository results directory')
    target=output_file(a.out);temporary=target.with_suffix(target.suffix+'.tmp')
    omitted=[]
    files=[f for f in selected(ROOT,source_only=a.source_only,include_replay=a.include_replay,include_media=a.include_media,
                              review=a.review,results=folders,evidence_jobs=a.evidence_job,excluded=omitted,results_only=a.results_only)
           if f.resolve() not in (target.resolve(),temporary.resolve())]
    try:
        with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED,compresslevel=9 if a.review else 6) as archive,BatchProgress('Package',len(files),workers=1) as progress:
            for file in files:
                archive.write(file,str(Path(ROOT.name)/file.relative_to(ROOT)))
                progress.update(str(file.relative_to(ROOT)))
            if a.review or a.results_only:
                manifest=dict(schema=1,mode='results_only_review' if a.results_only and a.review else 'results_only' if a.results_only else 'review',results=[str(x.relative_to(ROOT)) for x in folders],
                              evidence_jobs=a.evidence_job,
                              interpretation=('Selected results only; source and old evidence deliberately omitted. Execution provenance remains in design and episode records.' if a.results_only else
                                  'Source and outcome records retained; omitted streams remain in the original results and cannot be reconstructed from outcomes.'),
                              included=[dict(path=str(f.relative_to(ROOT)),bytes=f.stat().st_size) for f in files],excluded=omitted)
                archive.writestr(str(Path(ROOT.name)/'archive_manifest.json'),json.dumps(manifest,indent=2))
        temporary.replace(target)
    except BaseException:
        target.unlink(missing_ok=True);temporary.unlink(missing_ok=True);raise
    print(f'Saved {target} ({target.stat().st_size/1e6:.1f} MB; {len(files)} files)')
    if a.review:
        counts=Counter(x['reason'] for x in omitted)
        print('Omitted bulk files: '+', '.join(f'{k}={v}' for k,v in sorted(counts.items())))
    return 0
if __name__=='__main__':raise SystemExit(main())
