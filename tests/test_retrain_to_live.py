"""End-to-end tests for Admin Dashboard retrain -> atomic swap -> live hot-reload."""

from __future__ import annotations

import json
import time
from pathlib import Path
import numpy as np
import pytest
import yaml

from silentspeak.collector import GestureSampleCollector
from silentspeak.database import SilentSpeakDB
from silentspeak.features import RAW_FEATURE_DIM, SEQ_LEN, normalize
from silentspeak.model import ONNXGestureClassifier, build_model, save_model_bundle
from silentspeak.postprocess import TemporalSmoother


def _synth_sign(rng: np.random.Generator, mode: int) -> np.ndarray:
    seq = np.zeros((SEQ_LEN, 51, 3), dtype=np.float32)
    seq[:, 0] = [0.5, 0.25, 0.0]
    seq[:, 1] = [0.4, 0.40, 0.0]
    seq[:, 2] = [0.6, 0.40, 0.0]
    t = np.linspace(0.0, 1.0, SEQ_LEN, dtype=np.float32)
    if mode == 0:
        seq[:, 30:51, 0] = 0.68 + 0.07 * np.sin(2 * np.pi * t)[:, None]
        seq[:, 30:51, 1] = 0.35
    elif mode == 1:
        seq[:, 9:30, 0] = 0.32 - 0.07 * np.cos(2 * np.pi * t)[:, None]
        seq[:, 9:30, 1] = 0.48
    else:
        seq[:, 30:51, 0] = 0.50
        seq[:, 30:51, 1] = 0.22 + 0.09 * np.sin(2 * np.pi * t)[:, None]
    nz = np.any(seq != 0.0, axis=-1)
    seq[nz] += rng.normal(0.0, 0.003, size=seq[nz].shape).astype(np.float32)
    return seq.reshape(SEQ_LEN, RAW_FEATURE_DIM)


def test_stable_class_index_preservation(tmp_path: Path) -> None:
    from scripts.prepare_dataset import resolve_stable_classes

    cls_file = tmp_path / "classes.json"
    cls_file.write_text(json.dumps(["Bank", "Hello", "School"]), encoding="utf-8")
    merged = resolve_stable_classes(cls_file, ["School", "Apple", "Bank", "Hello", "Bye"])
    assert merged[:3] == ["Bank", "Hello", "School"]
    assert merged[3:] == ["Apple", "Bye"]


@pytest.mark.requires_torch
def test_live_classifier_auto_reloads_and_smoother_handles_new_class_count(tmp_path: Path) -> None:
    onnx_path = tmp_path / "silentspeak_v2.onnx"
    classes_path = tmp_path / "classes.json"

    m2 = build_model("compact_cnn_bigru", input_dim=454, num_classes=2).eval()
    save_model_bundle(m2, ["Bank", "Hello"], onnx_path, classes_path, arch="compact_cnn_bigru")

    live_clf = ONNXGestureClassifier(onnx_path, classes_path, auto_reload_interval_sec=0.0)
    smoother = TemporalSmoother(confidence_threshold=0.0, margin_threshold=0.0, majority_min_votes=2)

    rng = np.random.default_rng(1)
    feat = normalize(_synth_sign(rng, 0))
    _, _, probs2 = live_clf.predict(feat)
    assert probs2.shape == (2,)
    smoother.update(probs2, live_clf.classes)

    # Simulate Admin Dashboard retrain adding a 3rd class ("Water") on disk while live keeps running
    time.sleep(0.02)
    m3 = build_model("compact_cnn_bigru", input_dim=454, num_classes=3).eval()
    save_model_bundle(
        m3, ["Bank", "Hello", "Water"], onnx_path, classes_path, arch="compact_cnn_bigru"
    )

    _, _, probs3 = live_clf.predict(feat)
    assert probs3.shape == (3,)
    assert live_clf.classes == ["Bank", "Hello", "Water"]
    res = smoother.update(probs3, live_clf.classes)
    assert res.label in live_clf.classes
    assert (tmp_path / "backups").is_dir()
    assert (tmp_path / "silentspeak_v2.meta.json").is_file()


@pytest.mark.requires_torch
def test_dashboard_record_retrain_live_pipeline_end_to_end(
    tmp_path: Path, monkeypatch
) -> None:
    from scripts.prepare_dataset import augment_raw_sequence, prepare_dataset
    from scripts.train import run_training
    rng = np.random.default_rng(12)
    raw_dir = tmp_path / "data" / "raw"
    vocab_path = tmp_path / "data" / "vocabulary.json"
    vocab_path.parent.mkdir(parents=True, exist_ok=True)
    vocab_path.write_text(json.dumps({"gestures": {}}, indent=2), encoding="utf-8")

    db = SilentSpeakDB(tmp_path / "data" / "silentspeak.db")
    collector = GestureSampleCollector(raw_dir, vocab_path, db=db)

    try:
        # Existing 2 base classes saved under SESSION_* groups
        for lbl, mode in (("BaseA", 0), ("BaseB", 1)):
            for s in range(3):
                for _ in range(4):
                    collector.save_sequence(lbl, _synth_sign(rng, mode), signer_code=f"SESSION_{s}")

        cfg_data = {
            "inference": {
                "model_path": "artifacts/models/silentspeak_v2.onnx",
                "classes_path": "artifacts/models/classes.json",
                "retrain_arch": "compact_cnn_bigru",
                "min_samples_per_class": 10,
                "min_samples_hard_limit": 3,
            },
            "paths": {
                "vocabulary_path": "data/vocabulary.json",
                "database_path": "data/silentspeak.db",
                "raw_data_dir": "data/raw",
                "processed_data_dir": "data/processed",
                "artifacts_dir": "artifacts",
            },
        }
        cfg_file = tmp_path / "config.yaml"
        cfg_file.write_text(yaml.safe_dump(cfg_data), encoding="utf-8")

        from silentspeak import config as cfg_mod

        monkeypatch.setattr(cfg_mod, "DEFAULT_CONFIG_PATH", cfg_file)

        # Initial model on 2 classes + keep live ONNXGestureClassifier active across retrain
        init_classes = ["BaseA", "BaseB"]
        onnx_dst = tmp_path / "artifacts" / "models" / "silentspeak_v2.onnx"
        cls_dst = tmp_path / "artifacts" / "models" / "classes.json"
        save_model_bundle(
            build_model("compact_cnn_bigru", 454, 2),
            init_classes,
            onnx_dst,
            cls_dst,
            arch="compact_cnn_bigru",
        )
        live_clf = ONNXGestureClassifier(onnx_dst, cls_dst, auto_reload_interval_sec=0.0)
        assert live_clf.classes == ["BaseA", "BaseB"]

        # Record a brand-new custom sign ("CustomWave") from Admin Dashboard (10 samples, S01)
        for _ in range(10):
            collector.save_sequence(
                "CustomWave",
                augment_raw_sequence(_synth_sign(rng, 2), rng, strong=False),
                signer_code="S01",
                domain="Hospital",
                phrase_text="Custom wave sign.",
            )

        prep = prepare_dataset(
            aug_multiplier=4,
            min_train_per_class=48,
            seed=42,
            import_source=False,
        )
        assert prep["classes"] == ["BaseA", "BaseB", "CustomWave"]

        train_res = run_training(arch="tcn_1d", epochs=12, batch_size=16, seed=42)
        assert train_res["num_classes"] == 3

        # Live classifier picks up the newly retrained model automatically without restart
        test_feat = normalize(_synth_sign(rng, 2))
        pred, conf, probs = live_clf.predict(test_feat)
        assert live_clf.classes == ["BaseA", "BaseB", "CustomWave"]
        assert probs.shape == (3,)
        assert pred == "CustomWave"
        assert conf >= 0.70
    finally:
        db.close()
