"""Optional NeuralSet 0.5 / NeuralBench EEG extractor integration."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
from neuralset.extractors import EegExtractor
from neuralset.extractors.neuro import _scaler_header
from sklearn import preprocessing

from .alignment import SymmetricAIRMAligner

Calibration = Literal["train_only", "offline_subject"]


def _windows(signal: np.ndarray, samples: int) -> np.ndarray:
    """Slice a continuous recording into non-overlapping (N, C, T) windows."""
    n = signal.shape[-1] // samples
    if not n:
        raise ValueError("An EEG recording has no complete calibration windows")
    return signal[:, : n * samples].reshape(len(signal), n, samples).transpose(1, 0, 2)


def _align_signal(signal: np.ndarray, samples: int, whitener: np.ndarray) -> np.ndarray:
    """Align a full recording while keeping its exact sample length."""
    align = SymmetricAIRMAligner()
    windows = _windows(signal, samples)
    out = align.transform_recording(windows, whitener).transpose(1, 0, 2).reshape(len(signal), -1)
    if out.shape[-1] < signal.shape[-1]:
        tail = signal[:, out.shape[-1] :]
        out = np.concatenate([out, align.transform_recording(tail[None], whitener)[0]], axis=1)
    return out


class RecordingAIRMEegExtractor(EegExtractor):
    """Apply a saved symmetric AIRM whitener after resampling and before NeuralSet scaling."""

    airm_path: str
    airm_sha256: str

    def _preprocess_raw(self, raw: Any, event: Any) -> Any:
        manifest = Path(self.airm_path).read_bytes()
        if hashlib.sha256(manifest).hexdigest() != self.airm_sha256:
            raise ValueError("Recording AIRM calibration digest mismatch")
        spec = json.loads(manifest)
        key = str(event.subject) if spec["calibration"] == "offline_subject" else "train"
        item = spec["maps"][key]
        unscaled = self.model_copy(update={"scaler": None})
        ta = EegExtractor._preprocess_raw(unscaled, raw, event)
        if ta.ch_names != item["channels"] or ta.frequency != spec["frequency"]:
            raise ValueError(
                "Recording AIRM channel order or sampling rate differs from calibration"
            )
        aligned = _align_signal(ta.data, spec["samples"], np.asarray(item["whitener"]))
        if self.scaler is not None:
            scaler = getattr(preprocessing, self.scaler)()
            aligned = scaler.fit_transform(aligned.T).T
            ta.header.update(_scaler_header(scaler))
        if not np.isfinite(aligned).all():
            raise ValueError("Non-finite recording AIRM output")
        ta.data = aligned.astype(np.float32, copy=False)
        return ta


def recording_airm_overrides(
    data: Any, path: str | Path, *, calibration: Calibration = "train_only"
) -> dict[str, str]:
    """Build NeuralBench config overrides for symmetric AIRM whitening on tiled EEG."""
    if calibration not in ("train_only", "offline_subject"):
        raise ValueError(f"Unknown calibration: {calibration}")
    if type(data.neuro) is not EegExtractor or data.neuro.frequency == "native":
        raise ValueError("Specify an EegExtractor with an explicit sampling rate")
    if data.start or data.neuro.offset or not data.duration or data.stride != data.duration:
        raise ValueError("Use non-overlapping EEG windows starting at recording onset")
    frequency = float(data.neuro.frequency)
    samples = round(frequency * data.duration)
    if samples < 2:
        raise ValueError("Need at least two samples per window")
    events = data.study.run()
    eeg = events.loc[events["type"] == "Eeg"]
    if eeg.empty or eeg[["split", "subject"]].isna().any().any():
        raise ValueError("Missing EEG recordings, split or subject identifiers")
    subjects = eeg.subject.astype(str)
    if (subjects.str.len() == 0).any() or (eeg.groupby(subjects).split.nunique() != 1).any():
        raise ValueError("A subject is missing or spans multiple splits")
    if "train" not in set(eeg.split) or not set(eeg.split) <= {"train", "val", "test"}:
        raise ValueError("Expected train and optional val/test EEG splits")
    if calibration == "train_only":
        eeg = eeg.loc[eeg.split == "train"]

    config = data.neuro.model_dump()
    config.update(scaler=None, store_dtype="float32")
    config["infra"]["cluster"] = None
    source = EegExtractor(**config)
    events_to_fit = source._event_types_helper.extract(eeg)
    channels: dict[str, list[str]] = {}
    blocks: dict[str, list[np.ndarray]] = {}
    for event, ta in zip(events_to_fit, source._get_data(events_to_fit), strict=True):
        key = str(event.subject) if calibration == "offline_subject" else "train"
        if channels.setdefault(key, ta.ch_names) != ta.ch_names or ta.frequency != frequency:
            raise ValueError("Incompatible montages or sampling rates within calibration group")
        blocks.setdefault(key, []).append(_windows(np.asarray(ta.data), samples))
    if not blocks or sum(map(len, blocks.values())) != len(eeg):
        raise ValueError("Incomplete EEG calibration inventory")

    aligner = SymmetricAIRMAligner()
    maps = {}
    for key, chunks in blocks.items():
        x = np.concatenate(chunks)
        maps[key] = {
            "channels": channels[key],
            "n_runs": len(chunks),
            "n_windows": len(x),
            "whitener": aligner.fit_whitener(x).tolist(),
        }
    manifest = {
        "calibration": calibration,
        "subjects_by_split": {
            str(split): sorted(set(group.subject.astype(str)))
            for split, group in eeg.groupby("split", observed=True)
        },
        "samples": samples,
        "frequency": frequency,
        "aligner": vars(aligner),
        "maps": maps,
    }
    payload = json.dumps(manifest, allow_nan=False, sort_keys=True).encode()
    dest = Path(path).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(payload)
    return {
        "data.neuro.name": RecordingAIRMEegExtractor.__name__,
        "data.neuro.airm_path": str(dest),
        "data.neuro.airm_sha256": hashlib.sha256(payload).hexdigest(),
    }
