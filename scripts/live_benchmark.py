"""Standalone CLI live test script for SilentSpeak (no UI dependencies).

Records predictions across multiple attempts per sign using live webcam + MediaPipe
Holistic + ONNXGestureClassifier + TemporalSmoother, and prints a per-sign accuracy table.
Supports --offline-replay to benchmark the exact live buffer & smoother on dataset_v2 test clips.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from silentspeak.capture import WebcamCapture  # noqa: E402
from silentspeak.config import load_config  # noqa: E402
from silentspeak.features import SEQ_LEN, normalize  # noqa: E402
from silentspeak.landmarks import HolisticExtractor  # noqa: E402
from silentspeak.model import ONNXGestureClassifier  # noqa: E402
from silentspeak.postprocess import TemporalSmoother  # noqa: E402


def run_live_attempt(
    cap: WebcamCapture,
    extractor: HolisticExtractor,
    clf: ONNXGestureClassifier,
    smoother: TemporalSmoother,
    timeout_sec: float = 5.0,
) -> Tuple[Optional[str], float, float]:
    """Capture one live sign attempt using the exact live sliding window & smoother."""
    smoother.reset()
    seq_buffer: deque[np.ndarray] = deque(maxlen=SEQ_LEN)
    hand_flags: deque[bool] = deque(maxlen=SEQ_LEN)

    best_label: Optional[str] = None
    best_conf: float = 0.0
    t_start = time.perf_counter()

    while (time.perf_counter() - t_start) < timeout_sec:
        ok, frame = cap.get_frame()
        if not ok or frame is None:
            continue
        ts_ms = int(time.perf_counter() * 1000)
        ext = extractor.extract(frame, timestamp_ms=ts_ms)
        seq_buffer.append(ext.vector)
        hand_flags.append(ext.hand_detected)

        if len(seq_buffer) == SEQ_LEN and sum(hand_flags) >= 10:
            feat = normalize(np.stack(list(seq_buffer), axis=0))
            _, _, probs = clf.predict(feat)
            res = smoother.update(probs, clf.classes)
            if res.is_confident and res.confidence >= best_conf:
                best_label = res.emitted_label or res.label
                best_conf = float(res.confidence)
            if res.emitted_label is not None:
                return res.emitted_label, float(res.confidence), time.perf_counter() - t_start

    return best_label, best_conf, time.perf_counter() - t_start


def run_offline_replay(
    clf: ONNXGestureClassifier,
    smoother: TemporalSmoother,
    signs: Optional[List[str]] = None,
    mirrored: bool = True,
) -> List[Dict[str, object]]:
    """Replay untouched dataset_v2 test sequences through the live smoother."""
    cfg = load_config()
    data = np.load(cfg.resolve(cfg.paths.processed_data_dir) / "dataset_v2.npz")
    X_te = data["X_test_mir"] if mirrored else data["X_test"]
    y_te = data["y_test"]
    classes = clf.classes
    target_set = set(signs) if signs else set(classes)

    results: List[Dict[str, object]] = []
    for ci, cname in enumerate(classes):
        if cname not in target_set:
            continue
        idxs = np.where(y_te == ci)[0]
        for attempt_i, sample_i in enumerate(idxs, start=1):
            smoother.reset()
            seq = X_te[sample_i]
            _, _, probs = clf.predict(seq)
            # Simulate steady sliding-window frames hitting the smoother
            emitted: Optional[str] = None
            last_conf = float(np.max(probs))
            for _ in range(smoother.majority_min_votes + 1):
                res = smoother.update(probs, classes)
                if res.emitted_label is not None:
                    emitted = res.emitted_label
                    last_conf = float(res.confidence)
                    break
            pred = emitted or classes[int(np.argmax(probs))]
            results.append(
                {
                    "expected": cname,
                    "attempt": attempt_i,
                    "predicted": pred,
                    "confidence": round(last_conf, 4),
                    "correct": pred == cname,
                    "accepted_by_smoother": emitted is not None,
                }
            )
    return results


def print_accuracy_table(results: List[Dict[str, object]]) -> Dict[str, object]:
    by_sign: Dict[str, List[Dict[str, object]]] = {}
    for row in results:
        by_sign.setdefault(str(row["expected"]), []).append(row)

    print("\n=== PER-SIGN LIVE BENCHMARK ACCURACY TABLE ===")
    print(f"{'Sign':<18} {'Attempts':>8} {'Correct':>8} {'Accuracy':>9} {'AvgConf':>8} {'Predictions'}")
    print("-" * 78)
    total_n = 0
    total_ok = 0
    per_sign_summary = {}
    for sign in sorted(by_sign.keys()):
        rows = by_sign[sign]
        n = len(rows)
        ok = sum(1 for r in rows if r["correct"])
        acc = ok / max(1, n)
        avg_c = float(np.mean([float(r["confidence"]) for r in rows]))
        preds = [str(r["predicted"]) for r in rows]
        total_n += n
        total_ok += ok
        per_sign_summary[sign] = {"attempts": n, "correct": ok, "accuracy": round(acc, 4)}
        print(f"{sign:<18} {n:>8d} {ok:>8d} {acc:>8.1%} {avg_c:>8.2f} {preds}")

    overall = total_ok / max(1, total_n)
    print("-" * 78)
    print(f"{'OVERALL':<18} {total_n:>8d} {total_ok:>8d} {overall:>8.1%}")
    return {"overall_accuracy": round(overall, 4), "total_attempts": total_n, "per_sign": per_sign_summary}


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone CLI live benchmark for SilentSpeak.")
    parser.add_argument(
        "--signs",
        nargs="+",
        default=None,
        help=(
            "Subset of sign names to test "
            "(defaults to first 6 classes interactively or all in replay)."
        ),
    )
    parser.add_argument("--attempts", type=int, default=3, help="Live attempts per sign.")
    parser.add_argument("--camera", type=int, default=None, help="Webcam index override.")
    parser.add_argument(
        "--offline-replay",
        action="store_true",
        help="Replay dataset_v2 test samples without camera.",
    )
    parser.add_argument("--unmirrored", action="store_true", help="Use unmirrored replay split.")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON report path.")
    args = parser.parse_args()

    cfg = load_config()
    clf = ONNXGestureClassifier(
        cfg.resolve(cfg.inference.model_path),
        cfg.resolve(cfg.inference.classes_path),
    )
    smoother = TemporalSmoother(
        confidence_threshold=cfg.inference.confidence_threshold,
        margin_threshold=cfg.inference.margin_threshold,
        smoothing_window=cfg.inference.smoothing_window,
        majority_min_votes=cfg.inference.majority_min_votes,
        cooldown_frames=cfg.inference.cooldown_frames,
    )

    if args.offline_replay:
        rows = run_offline_replay(clf, smoother, signs=args.signs, mirrored=not args.unmirrored)
        summary = print_accuracy_table(rows)
    else:
        signs = args.signs or clf.classes[:6]
        mp_path = (
            cfg.resolve(cfg.paths.artifacts_dir)
            / "mediapipe_models"
            / "holistic_landmarker.task"
        )
        cam = WebcamCapture(
            camera_index=args.camera if args.camera is not None else cfg.camera.index,
            width=cfg.camera.width,
            height=cfg.camera.height,
            fps=cfg.camera.fps,
            flip_horizontal=cfg.camera.flip_horizontal,
        )
        if not cam.open():
            raise RuntimeError("Could not open webcam. Run with --offline-replay to test without a camera.")
        extractor = HolisticExtractor(
            mp_path,
            min_detection_confidence=cfg.landmarks.min_detection_confidence,
            min_tracking_confidence=cfg.landmarks.min_tracking_confidence,
            use_video_mode=True,
        )
        rows = []
        try:
            for sign in signs:
                for attempt in range(1, args.attempts + 1):
                    print(
                        f"\nPerform '{sign}' ({attempt}/{args.attempts}) in 2 seconds...",
                        flush=True,
                    )
                    time.sleep(2.0)
                    print("  Recording...", flush=True)
                    pred, conf, secs = run_live_attempt(cam, extractor, clf, smoother)
                    pred_str = pred or "UNKNOWN"
                    print(f"  Predicted: {pred_str} (conf={conf:.2f}, {secs:.1f}s)", flush=True)
                    rows.append(
                        {
                            "expected": sign,
                            "attempt": attempt,
                            "predicted": pred_str,
                            "confidence": round(conf, 4),
                            "correct": pred_str == sign,
                        }
                    )
            summary = print_accuracy_table(rows)
        finally:
            extractor.close()
            cam.close()

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        payload = {"summary": summary, "attempts": rows}
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
