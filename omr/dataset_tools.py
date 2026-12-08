"""Dataset preparation and calibrated semantic risk projection.

Semantic risk is a declared label proxy. It is neither OMR's slip belief nor
a closed-loop supervisor result. No implicit dataset ontology is guessed.
"""
from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
from .dataset_evaluation import RiskMetrics,load_array,validate_manifest


def file_sha256(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):value.update(chunk)
    return value.hexdigest()


def decode_rgb(labels,palette):
    labels=np.asarray(labels)
    if labels.ndim!=3 or labels.shape[-1]!=3 or labels.dtype!=np.uint8:
        raise ValueError('RGB masks must be H by W by 3 uint8')
    colors={}
    for color,value in palette.items():
        parts=color.split(',')
        if len(parts)!=3 or any(not p.isdecimal() or not 0<=int(p)<=255 for p in parts):
            raise ValueError('Palette keys must be R,G,B decimal triples')
        if type(value) is not int or not 0<=value<=65535:raise ValueError('Palette IDs must be integers in [0,65535]')
        colors[sum(int(p)<<(8*(2-i)) for i,p in enumerate(parts))]=value
    packed=(labels[...,0].astype(np.uint32)<<16)|(labels[...,1].astype(np.uint32)<<8)|labels[...,2]
    unique,inverse=np.unique(packed,return_inverse=True)
    unknown=set(unique.tolist())-set(colors)
    if unknown:raise ValueError(f'Unmapped RGB colors: {sorted(unknown)[:12]}')
    return np.asarray([colors[int(x)] for x in unique],dtype=np.uint16)[inverse].reshape(packed.shape)


def class_probabilities_to_risk(values,class_mapping,*,logits=False):
    """Sum hazard-class probability with an explicit complete channel ontology.

    All model channels must map to 0 or 1. Ignore classes belong in evaluation
    label mapping, not in silent probability renormalization. Binary sigmoid
    heads are intentionally separate from multi-class softmax heads.
    """
    values=np.asarray(values,dtype=np.float64)
    if values.ndim!=3 or not np.isfinite(values).all():raise ValueError('Expected finite C,H,W class scores')
    if set(class_mapping)!={str(i) for i in range(values.shape[0])} or any(type(v) is not int or v not in (0,1) for v in class_mapping.values()):
        raise ValueError('Model class mapping must map every channel index to 0 or 1')
    if logits:
        shifted=values-values.max(axis=0,keepdims=True);values=np.exp(shifted);values/=values.sum(axis=0,keepdims=True)
    if np.any((values<0)|(values>1)) or not np.allclose(values.sum(axis=0),1,atol=1e-5):
        raise ValueError('Class probabilities must sum to one at each pixel')
    hazard=[int(k) for k,v in class_mapping.items() if v==1]
    if not hazard or len(hazard)==values.shape[0]:raise ValueError('Model ontology needs both hazard and nonhazard classes')
    return values[hazard].sum(axis=0).astype(np.float32)


def prepare(catalog_path,out):
    """Resolve a frame catalog and decode labels once, with complete provenance."""
    catalog_path=Path(catalog_path).resolve();data=json.loads(catalog_path.read_text())
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    manifest={k:copy.deepcopy(data[k]) for k in ('dataset','release','source_url','mapping','mapping_rationale','splits')}
    manifest.update(threshold=.5,threshold_selection='prespecified',records=[],
        provenance=dict(prediction=dict(description='Pending external predictions',development_sequences=[])),
        preparation=dict(catalog_sha256=file_sha256(catalog_path),label_files=[]))
    for i,row in enumerate(data['records']):
        image=(catalog_path.parent/row['image']).resolve();label=(catalog_path.parent/row['labels']).resolve()
        if not image.is_file() or not label.is_file():raise ValueError(f'Missing image/label for frame {i}')
        labels=load_array(label,labels=True)
        if labels.ndim==3:labels=decode_rgb(labels,data.get('palette',{}))
        if labels.ndim!=2 or labels.dtype.kind not in 'iu':raise ValueError('Prepared image labels must be integer H,W masks')
        from PIL import Image
        with Image.open(image) as source:
            if source.size!=(labels.shape[1],labels.shape[0]):raise ValueError('Image and label resolutions differ')
        target=out/'labels'/f'{i:08d}.npy';target.parent.mkdir(exist_ok=True);np.save(target,labels,allow_pickle=False)
        manifest['records'].append(dict(sequence=row['sequence'],frame=row['frame'],image=str(image),
             labels=str(target),prediction=str(out/'pending'/f'{i:08d}.npy')))
        manifest['preparation']['label_files'].append(dict(source=str(label),sha256=file_sha256(label)))
    # Validate split identities and mapping before any model is run.
    for split in ('validation','test'):
        if any(row['sequence'] in manifest['splits'][split] for row in manifest['records']):
            validate_manifest(manifest,split,out)
    write_json(out/'manifest.json',manifest)
    return out/'manifest.json'


def write_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');temporary.replace(path)


def absolute_manifest(path):
    path=Path(path).resolve();data=json.loads(path.read_text())
    for row in data['records']:
        for key in ('image','labels','prediction','expert_prediction'):
            if key in row:row[key]=str((path.parent/row[key]).resolve())
    return data


def start_prediction_run(manifest,key,directory):
    """Invalidate old arrays and calibration only for the model being replaced.

    A partial inference pass must not silently retain test outputs from old
    weights while attaching the new model's provenance to them.
    """
    if key not in ('prediction','expert_prediction'):raise ValueError('Unknown prediction key')
    thresholds=manifest.setdefault('thresholds',{})
    selections=manifest.setdefault('threshold_selection_by_model',{})
    for name in ('prediction','expert_prediction'):
        if any(name in row for row in manifest['records']):
            thresholds.setdefault(name,manifest['threshold'])
            selections.setdefault(name,manifest.get('threshold_selection','prespecified'))
    thresholds[key]=.5
    selections[key]='prespecified'
    manifest.setdefault('threshold_calibrations',{}).pop(key,None)
    for i,row in enumerate(manifest['records']):
        row[key]=str(Path(directory).resolve()/'pending'/f'{i:08d}.npy')


def select_threshold(manifest_path,*,key='prediction',candidates=None):
    """Select balanced error on validation sequence means; never inspect test arrays."""
    path=Path(manifest_path).resolve();data=absolute_manifest(path)
    mapping,records,_=validate_manifest(data,'validation',path.parent)
    candidates=np.asarray(candidates if candidates is not None else np.linspace(.05,.95,19),dtype=float)
    if candidates.ndim!=1 or not len(candidates) or not np.isfinite(candidates).all() or np.any((candidates<=0)|(candidates>=1)):
        raise ValueError('Threshold grid must be finite and strictly inside (0,1)')
    if key not in ('prediction','expert_prediction'):raise ValueError('Unknown prediction key')
    scores=[]
    # Retain only confusion counts for each threshold and sequence; pixels are
    # streamed frame by frame rather than concatenating a dataset in memory.
    groups={}
    files=[]
    for row in records:
        y=load_array(row['labels'],labels=True);p=load_array(row[key])
        files.append(dict(sequence=row['sequence'],frame=row['frame'],labels_sha256=file_sha256(row['labels']),prediction_sha256=file_sha256(row[key])))
        for threshold in candidates:
            accumulator=groups.setdefault((float(threshold),row['sequence']),RiskMetrics())
            accumulator.add(y,p,mapping,float(threshold))
    for threshold in candidates:
        values=[groups[float(threshold),sequence].summary()['balanced_accuracy'] for sequence in sorted({r['sequence'] for r in records})]
        if any(value is None for value in values):raise ValueError('Threshold selection needs both classes in every validation sequence')
        scores.append(dict(threshold=float(threshold),sequence_macro_balanced_accuracy=float(np.mean(values))))
    # Fixed tie break prefers the threshold closest to 0.5, then the smaller one.
    best=min(scores,key=lambda row:(-row['sequence_macro_balanced_accuracy'],abs(row['threshold']-.5),row['threshold']))
    return dict(**best,key=key,selection_split='validation',validation_sequences=sorted({r['sequence'] for r in records}),
                manifest_sha256=file_sha256(path),grid=scores,selection_files=files,
                objective='Maximize sequence macro balanced accuracy; fixed closest-to-0.5 then smaller-threshold tie break')
