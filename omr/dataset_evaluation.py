"""Evaluate externally generated hazard probabilities on semantic datasets.

Semantic hazard labels are an explicit task proxy, not measured slip, battery
energy, a reconstructed simulator, or a closed-loop navigation benchmark.
Frames are pooled within sequences; uncertainty resamples whole sequences.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path

import numpy as np


@dataclass
class RiskMetrics:
    bins: int = 10
    count: int = 0
    ignored: int = 0
    brier_sum: float = 0.
    log_sum: float = 0.
    # Rows are true 0/1; columns are thresholded predicted 0/1.
    confusion: np.ndarray = field(default_factory=lambda: np.zeros((2, 2), dtype=np.int64))
    bin_count: np.ndarray = field(init=False)
    bin_probability: np.ndarray = field(init=False)
    bin_positive: np.ndarray = field(init=False)

    def __post_init__(self):
        if type(self.bins) is not int or self.bins<1:raise ValueError('bins must be a positive integer')
        self.bin_count = np.zeros(self.bins, dtype=np.int64)
        self.bin_probability = np.zeros(self.bins)
        self.bin_positive = np.zeros(self.bins)

    def add(self, labels, probability, mapping, threshold):
        labels, probability = np.asarray(labels), np.asarray(probability)
        if labels.shape != probability.shape or labels.ndim not in (1, 2):
            raise ValueError("Labels and probabilities must have identical 1D/2D shapes")
        if labels.dtype.kind not in "iu" or labels.size == 0:
            raise ValueError("Labels must be nonempty integer class IDs; decode RGB masks first")
        if probability.dtype.kind not in "fiu" or not np.isfinite(probability).all():
            raise ValueError("Probabilities must be finite numeric values")
        if np.any((probability < 0) | (probability > 1)):
            raise ValueError("Probabilities must be in [0,1]; logits are not accepted")
        unknown = set(np.unique(labels).tolist()) - set(mapping)
        if unknown:
            raise ValueError(f"Unmapped semantic IDs: {sorted(unknown)}")
        target = np.full(labels.shape, -1, dtype=np.int8)
        for key, value in mapping.items():
            if value is not None:
                target[labels == key] = value
        mask = target >= 0
        y, p = target[mask], probability[mask].astype(float)
        self.ignored += int((~mask).sum())
        self.count += int(mask.sum())
        self.brier_sum += float(np.square(p - y).sum())
        clipped = np.clip(p, 1e-15, 1 - 1e-15)
        self.log_sum += float(-(y * np.log(clipped) + (1 - y) * np.log1p(-clipped)).sum())
        self.confusion += np.bincount(y * 2 + (p >= threshold), minlength=4).reshape(2, 2)
        index = np.minimum((p * self.bins).astype(int), self.bins - 1)
        self.bin_count += np.bincount(index, minlength=self.bins)
        self.bin_probability += np.bincount(index, weights=p, minlength=self.bins)
        self.bin_positive += np.bincount(index, weights=y, minlength=self.bins)

    def summary(self):
        tn, fp, fn, tp = (int(x) for x in self.confusion.ravel())
        ratio = lambda a, b: a / b if b else None
        recall, specificity = ratio(tp, tp + fn), ratio(tn, tn + fp)
        return dict(
            valid_samples=self.count, ignored_samples=self.ignored,
            coverage=ratio(self.count, self.count + self.ignored),
            hazard_prevalence=ratio(tp + fn, self.count),
            brier=ratio(self.brier_sum, self.count), log_loss=ratio(self.log_sum, self.count),
            ece=ratio(float(np.abs(self.bin_probability - self.bin_positive).sum()), self.count),
            hazard_recall=recall, hazard_precision=ratio(tp, tp + fp),
            hazard_false_negative_rate=ratio(fn, tp + fn), hazard_iou=ratio(tp, tp + fp + fn),
            accuracy=ratio(tp + tn, self.count),
            balanced_accuracy=(recall + specificity) / 2 if recall is not None and specificity is not None else None,
            confusion=dict(tn=tn, fp=fp, fn=fn, tp=tp),
        )


def validate_manifest(manifest, split, base_directory=Path(".")):
    """Reject ambiguous mappings, frame duplicates and declared sequence leakage."""
    if not isinstance(manifest, dict):
        raise ValueError("Manifest must be a JSON object")
    for key in ("dataset", "release", "source_url", "mapping_rationale", "threshold_selection"):
        if not isinstance(manifest.get(key), str) or not manifest[key].strip():
            raise ValueError(f"Manifest needs nonempty {key}")
    if manifest["threshold_selection"] not in ("prespecified", "validation_only"):
        raise ValueError("threshold_selection must be prespecified or validation_only")
    threshold = manifest.get("threshold")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError("threshold must be finite and strictly between zero and one")
    thresholds=manifest.get('thresholds',{})
    if not isinstance(thresholds,dict) or set(thresholds)-{'prediction','expert_prediction'}:
        raise ValueError('thresholds must map prediction names to thresholds')
    if any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not 0<v<1 for v in thresholds.values()):
        raise ValueError('Per-model thresholds must be finite and strictly between zero and one')
    raw = manifest.get("mapping")
    if not isinstance(raw, dict) or not raw:
        raise ValueError("mapping must explicitly map class IDs to 0, 1 or null")
    mapping = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not key.isdecimal() or str(int(key)) != key:
            raise ValueError("mapping keys must be canonical nonnegative integer strings")
        if value is not None and (type(value) is not int or value not in (0, 1)):
            raise ValueError("mapping values must be integer 0, 1 or null")
        mapping[int(key)] = value
    splits = manifest.get("splits", {})
    if set(splits) != {"train", "validation", "test"} or split not in splits:
        raise ValueError("Declare train, validation and test sequence lists")
    sequence_split = {}
    for name, sequences in splits.items():
        if not isinstance(sequences, list):
            raise ValueError("splits must contain sequence lists")
        for sequence in sequences:
            if not isinstance(sequence, str) or not sequence or sequence in sequence_split:
                raise ValueError("Sequence IDs must be nonempty and disjoint across splits")
            sequence_split[sequence] = name
    calibrations=manifest.get('threshold_calibrations',{})
    if not isinstance(calibrations,dict) or set(calibrations)-{'prediction','expert_prediction'}:
        raise ValueError('Invalid threshold calibrations')
    for name,calibration in calibrations.items():
        used=calibration.get('validation_sequences',[])
        if (calibration.get('selection_split')!='validation' or calibration.get('key')!=name
                or not used or not set(used)<=set(splits['validation'])
                or thresholds.get(name)!=calibration.get('threshold')):
            raise ValueError('Threshold calibration must use only the declared validation sequences')
    records = manifest.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError("records must be a nonempty list")
    seen, paths, label_paths, selected = set(), {}, set(), []
    for row in records:
        if not isinstance(row, dict):
            raise ValueError("Each record must be an object")
        sequence, frame = row.get("sequence"), row.get("frame")
        if sequence not in sequence_split or not isinstance(frame, str) or not frame:
            raise ValueError("Every record needs a declared sequence and nonempty frame ID")
        key = (sequence, frame)
        if key in seen:
            raise ValueError("Duplicate sequence/frame record")
        seen.add(key)
        for field_name in ("labels", "prediction"):
            if not isinstance(row.get(field_name), str) or not row[field_name]:
                raise ValueError(f"Every record needs {field_name} path")
        label_path = (Path(base_directory) / row["labels"]).resolve()
        if label_path in label_paths:
            raise ValueError("One label file is reused by multiple frame records")
        label_paths.add(label_path)
        # Catch common accidental train/test file reuse even with renamed sequences.
        for field_name in ("labels", "prediction", "expert_prediction", "image"):
            if field_name not in row:
                continue
            if not isinstance(row[field_name], str) or not row[field_name]:
                raise ValueError(f"Every {field_name} path must be nonempty text")
            path_key = (field_name, (Path(base_directory) / row[field_name]).resolve())
            if path_key in paths and paths[path_key] != sequence_split[sequence]:
                raise ValueError("One file is declared in multiple splits")
            paths[path_key] = sequence_split[sequence]
        if sequence_split[sequence] == split:
            selected.append(row)
    if not selected:
        raise ValueError(f"No records for {split}")
    expert = any("expert_prediction" in row for row in selected)
    if expert and not all("expert_prediction" in row for row in selected):
        raise ValueError("Expert comparison requires predictions for every evaluated frame")
    for name in (["prediction", "expert_prediction"] if expert else ["prediction"]):
        provenance = manifest.get("provenance", {}).get(name, {})
        if not isinstance(provenance.get("description"), str) or not provenance["description"].strip():
            raise ValueError(f"Describe provenance for {name}")
        development = provenance.get("development_sequences")
        if not isinstance(development, list) or not all(isinstance(x, str) for x in development):
            raise ValueError(f"Declare development_sequences for {name}, possibly []")
        if set(development) & set(splits["test"]):
            raise ValueError("Test sequences appear in prediction development provenance")
    return mapping, selected, expert


def load_array(path, labels=False):
    path = Path(path)
    if path.suffix.lower() == ".npy":
        return np.load(path, allow_pickle=False)
    if labels and path.suffix.lower() == ".png":
        from PIL import Image
        with Image.open(path) as image:
            # Palette mode preserves class IDs; RGB masks require explicit decoding.
            return np.asarray(image).copy()
    raise ValueError("Labels accept .npy or integer-ID .png; probabilities require .npy")


def evaluate_manifest(path, *, split="test", bootstrap=2000, seed=0):
    if type(bootstrap) is not int or bootstrap < 100:
        raise ValueError("bootstrap must be an integer >=100")
    path = Path(path).resolve()
    raw = path.read_bytes()
    manifest = json.loads(raw)
    mapping, records, expert = validate_manifest(manifest, split, path.parent)
    names = ["prediction", "expert_prediction"] if expert else ["prediction"]
    pooled = {name: RiskMetrics() for name in names}
    groups = defaultdict(lambda: {name: RiskMetrics() for name in names})
    files = []
    # Hash evaluated bytes for reproducibility without requiring a live source gate.
    for row in records:
        labels_path = (path.parent / row["labels"]).resolve()
        labels = load_array(labels_path, labels=True)
        file_record = dict(sequence=row["sequence"], frame=row["frame"], files={})
        for name in ["labels"] + names:
            file_path = (path.parent / row[name]).resolve()
            file_record["files"][name] = dict(path=row[name], sha256=hashlib.sha256(file_path.read_bytes()).hexdigest())
        files.append(file_record)
        for name in names:
            probability = load_array(path.parent / row[name])
            threshold=manifest.get('thresholds',{}).get(name,manifest['threshold'])
            pooled[name].add(labels, probability, mapping, threshold)
            groups[row["sequence"]][name].add(labels, probability, mapping, threshold)
    summaries = {key: {name: value.summary() for name, value in group.items()} for key, group in sorted(groups.items())}
    if any(group[names[0]]["valid_samples"] == 0 for group in summaries.values()):
        raise ValueError("Each evaluated sequence needs at least one nonignored sample")
    metrics = ("brier", "log_loss", "ece", "hazard_recall", "hazard_false_negative_rate", "hazard_iou", "balanced_accuracy")
    macro = {}
    for name in names:
        macro[name] = {}
        for metric in metrics:
            values = [group[name][metric] for group in summaries.values() if group[name][metric] is not None]
            macro[name][metric] = dict(mean=float(np.mean(values)) if values else None, sequences=len(values))
    result = dict(
        protocol="semantic_hazard_proxy_v1", dataset=manifest["dataset"], release=manifest["release"],
        source_url=manifest["source_url"], split=split, frames=len(records), sequences=len(groups),
        manifest_sha256=hashlib.sha256(raw).hexdigest(), mapping=manifest["mapping"],
        mapping_rationale=manifest["mapping_rationale"], threshold=manifest["threshold"],
        threshold_selection=manifest["threshold_selection"], provenance=manifest["provenance"],
        thresholds={name:manifest.get('thresholds',{}).get(name,manifest['threshold']) for name in names},
        threshold_selection_by_model={name:manifest.get('threshold_selection_by_model',{}).get(name,manifest['threshold_selection']) for name in names},
        threshold_calibrations=manifest.get('threshold_calibrations',{}),
        pooled={name: value.summary() for name, value in pooled.items()},
        sequence_macro=macro, by_sequence=summaries, evaluated_files=files,
        scope="External semantic hazard proxy; no closed-loop navigation, slip, energy or expert driving claim",
    )
    if expert:
        rng = np.random.default_rng(seed)
        paired = {}
        for metric in metrics:
            delta = np.asarray([group["prediction"][metric] - group["expert_prediction"][metric]
                                for group in summaries.values()
                                if group["prediction"][metric] is not None and group["expert_prediction"][metric] is not None])
            interval = None
            if len(delta) > 1:
                # Resample whole sequence differences, never individual pixels.
                means = np.asarray([rng.choice(delta, len(delta), replace=True).mean() for _ in range(bootstrap)])
                interval = np.quantile(means, [.025, .975]).tolist()
            paired[metric] = dict(mean_prediction_minus_expert=float(delta.mean()) if len(delta) else None,
                                  paired_sequences=len(delta), ci95_sequence_bootstrap=interval)
        result["paired_expert"] = dict(metrics=paired, bootstrap=bootstrap, seed=seed,
                                       direction="Lower is better for brier, log_loss, ece and hazard_false_negative_rate",
                                       inference="Exploratory percentile intervals; sequences must be independently collected; no multiple-comparison correction")
    return result
