#!/usr/bin/env python3
"""Run a real MMSegmentation 1.x model in its own prepared model environment.

Use a locally obtained config and checkpoint with a verified class ontology.
No weights, dependencies or datasets are downloaded implicitly. Supports HRNet,
SegFormer and other MMSeg models; this adapter is not a claim of current SOTA.
"""
from __future__ import annotations
import argparse
import importlib.metadata
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from omr.dataset_tools import absolute_manifest,class_probabilities_to_risk,file_sha256,write_json,start_prediction_run
from omr.dataset_evaluation import load_array,validate_manifest
from omr.runtime import destination


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',required=True);parser.add_argument('--model-config',required=True)
    parser.add_argument('--checkpoint',required=True);parser.add_argument('--class-map',required=True)
    parser.add_argument('--source-url',required=True,help='Upstream implementation/model card URL')
    parser.add_argument('--revision',required=True,help='Upstream commit or release actually used')
    parser.add_argument('--development-sequences',nargs='+',required=True,help='All model training/tuning sequence IDs, or none')
    parser.add_argument('--device',default='cpu');parser.add_argument('--out',required=True)
    parser.add_argument('--key',choices=('prediction','expert_prediction'),default='prediction')
    parser.add_argument('--split',nargs='+',choices=('validation','test'),default=['validation','test'])
    args=parser.parse_args(argv)
    if 'none' in args.development_sequences and args.development_sequences!=['none']:parser.error('Use none alone')
    data=absolute_manifest(args.manifest);development=[] if args.development_sequences==['none'] else args.development_sequences
    if set(development)&set(data['splits']['test']):raise ValueError('Model development includes test sequences')
    mapping=json.loads(Path(args.class_map).read_text())
    files={name:dict(path=str(Path(path).resolve()),sha256=file_sha256(path)) for name,path in
           (('config',args.model_config),('checkpoint',args.checkpoint),('class_map',args.class_map))}
    from mmseg.apis import init_model,inference_model
    import numpy as np
    import torch
    out=destination(args.out).resolve();start=time.perf_counter()
    start_prediction_run(data,args.key,out)
    model=init_model(args.model_config,args.checkpoint,device=args.device)
    latency=[];input_files=[]
    selected=[r for r in data['records'] if any(r['sequence'] in data['splits'][split] for split in args.split)]
    if not selected:raise ValueError('No frames in requested splits')
    for i,row in enumerate(selected):
        image=Path(row['image']);t0=time.perf_counter()
        with torch.inference_mode():sample=inference_model(model,str(image))
        logits=sample.seg_logits.data.detach().cpu().numpy()
        if logits.shape[0]==1:raise ValueError('Binary sigmoid heads need a dedicated probability adapter; softmax is invalid')
        risk=class_probabilities_to_risk(logits,mapping,logits=True)
        labels=load_array(row['labels'],labels=True)
        if risk.shape!=labels.shape:raise ValueError('Model output resolution differs from labels; no implicit resize')
        target=out/f'{i:08d}.npy';np.save(target,risk,allow_pickle=False);row[args.key]=str(target)
        latency.append(time.perf_counter()-t0);input_files.append(dict(sequence=row['sequence'],frame=row['frame'],sha256=file_sha256(image)))
        if (i+1)%25==0 or i+1==len(selected):
            elapsed=time.perf_counter()-start
            print(f'{i+1}/{len(selected)} elapsed={elapsed:.1f}s ETA~{elapsed*(len(selected)-i-1)/(i+1):.1f}s',file=sys.stderr)
    data['provenance'][args.key]=dict(description='MMSegmentation semantic hazard projection',
        development_sequences=development,source_url=args.source_url,revision=args.revision,files=files,
        adapter_sha256=file_sha256(__file__),input_images=input_files,device=args.device,
        versions={name:importlib.metadata.version(name) for name in ('mmsegmentation','torch','numpy')},
        frames=len(selected),total_wall_s=time.perf_counter()-start,
        inference_projection_transfer_io_s=latency,
        timing_scope='Per-frame model inference, host transfer, risk projection and output write; includes first-frame warmup, excludes model initialization')
    for split in args.split:validate_manifest(data,split,out)
    write_json(out/'manifest.json',data);print(out/'manifest.json');return 0


if __name__=='__main__':
    try:raise SystemExit(main())
    except (ValueError,RuntimeError,OSError,ImportError) as error:print(f'ERROR: {error}',file=sys.stderr);raise SystemExit(2)
