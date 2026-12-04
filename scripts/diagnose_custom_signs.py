"""Standalone diagnostic tool to verify latest trained model & label map on saved sign samples."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from silentspeak.config import load_config  # noqa: E402
from silentspeak.features import mirror_raw_sequence, normalize  # noqa: E402
from silentspeak.model import ONNXGestureClassifier  # noqa: E402


def diagnose_labels(
    labels: list[str] | None = None,
    config_path: Path | None = None,
    max_per_class: int = 20,
    also_mirrored: bool = True,
) -> dict[str, dict[str, float]]:
    cfg = load_config(config_path)
    bundle = cfg.model_bundle_paths()
    raw_dir = cfg.resolve(cfg.paths.raw_data_dir)

    clf = ONNXGestureClassifier(bundle["onnx"], bundle["classes"])
    print(f"Loaded ONNX: {bundle['onnx']} (classes={len(clf.classes)})")
    if clf.model_metadata:
        print(
            f"Metadata: arch={clf.model_metadata.get('architecture')} "
            f"trained_at={clf.model_metadata.get('trained_at')}"
        )

    target_labels = labels or [d.name for d in sorted(raw_dir.iterdir()) if d.is_dir()]
    summary: dict[str, dict[str, float]] = {}

    for lbl in target_labels:
        cdir = raw_dir / lbl
        if not cdir.is_dir():
            print(f"[SKIP] Missing raw folder: {cdir}")
            continue
        files = sorted(cdir.glob("*.npy"))[:max_per_class]
        in_vocab = lbl in clf.classes
        ok_orig = 0
        ok_mir = 0
        confs: list[float] = []
        print(f"\n=== Label '{lbl}' (in_model={in_vocab}, samples={len(files)}) ===")
        for f in files:
            raw = np.load(f).astype(np.float32)
            pred, conf, probs = clf.predict(normalize(raw))
            top3 = [(clf.classes[i], round(float(probs[i]), 3)) for i in np.argsort(probs)[::-1][:3]]
            if pred == lbl:
                ok_orig += 1
            confs.append(conf)

            mir_txt = ""
            if also_mirrored:
                mpred, mconf, _ = clf.predict(normalize(mirror_raw_sequence(raw)))
                if mpred == lbl:
                    ok_mir += 1
                mir_txt = f" | mir={mpred}({mconf:.2f})"
            print(f"  {f.name:34s} -> {pred:15s} ({conf:.3f}){mir_txt} | top3={top3}")

        summary[lbl] = {
            "in_model": float(in_vocab),
            "total": float(len(files)),
            "orig_acc": ok_orig / max(1, len(files)),
            "mir_acc": (ok_mir / max(1, len(files))) if also_mirrored else 0.0,
            "mean_conf": float(np.mean(confs)) if confs else 0.0,
        }
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Diagnose latest saved ONNX model on saved .npy signs.")
    parser.add_argument("--labels", nargs="*", default=None, help="Specific labels to test.")
    parser.add_argument("--max-samples", type=int, default=12)
    args = parser.parse_args()
    diagnose_labels(labels=args.labels, max_per_class=args.max_samples)
