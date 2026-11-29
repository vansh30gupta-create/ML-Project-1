"""Unified dataset & prebuilt model manager (Kaggle API, Hugging Face, LRW/LRS, MediaPipe)."""

import argparse
import os
import sys
import urllib.request
from pathlib import Path
from typing import Dict, List
import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from silentspeak.config import load_config  # noqa: E402
from silentspeak.landmarks import HolisticExtractor  # noqa: E402
from silentspeak.lip_reader import LIP_FEATURE_DIM, LIP_SEQ_LEN, extract_lip_features  # noqa: E402


MEDIAPIPE_MODELS: Dict[str, str] = {
    "holistic_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/holistic_landmarker/"
        "holistic_landmarker/float16/latest/holistic_landmarker.task"
    ),
    "gesture_recognizer.task": (
        "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/"
        "gesture_recognizer/float16/latest/gesture_recognizer.task"
    ),
}

RECOMMENDED_KAGGLE_DATASETS: Dict[str, str] = {
    "sign-language-mnist": "datamunge/sign-language-mnist",
    "asl-alphabet": "grassknoted/asl-alphabet",
    "indian-sign-language-isl": "prathumarikeri/indian-sign-language-isl",
    "isl-dataset": "vaishnaviasonawane/indian-sign-language-dataset",
    "wlasl-processed": "risangbaskoro/wlasl-processed",
}

RECOMMENDED_HF_DATASETS: List[str] = [
    "dkourem/Multimodal_Greek_Sign_Language_and_Lip_Reading",
    "akasheroor/American-Sign-Language-Dataset",
    "louiecerv/american_sign_language",
]


def download_prebuilt_mediapipe(cfg_models_dir: Path) -> None:
    cfg_models_dir.mkdir(parents=True, exist_ok=True)
    for filename, url in MEDIAPIPE_MODELS.items():
        dst = cfg_models_dir / filename
        if dst.exists() and dst.stat().st_size > 100_000:
            print(f"[OK] MediaPipe prebuilt model already present: {dst}")
            continue
        print(f"Downloading {filename}...")
        urllib.request.urlretrieve(url, dst)
        print(f"[OK] Saved {dst} ({dst.stat().st_size / 1e6:.2f} MB)")


def has_kaggle_credentials() -> bool:
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    env_ok = bool(os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))
    token_ok = bool(os.environ.get("KAGGLE_API_TOKEN"))
    return kaggle_json.exists() or env_ok or token_ok


def download_kaggle_dataset(slug: str, dest_dir: Path) -> Path:
    if not has_kaggle_credentials():
        raise RuntimeError(
            "Kaggle API credentials not found. Place kaggle.json in "
            f"{Path.home() / '.kaggle' / 'kaggle.json'} or set KAGGLE_USERNAME and KAGGLE_KEY."
        )
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    out_dir = dest_dir / slug.replace("/", "__")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading Kaggle dataset '{slug}' -> {out_dir} ...")
    api.dataset_download_files(slug, path=str(out_dir), unzip=True)
    print(f"[OK] Downloaded and extracted Kaggle dataset: {out_dir}")
    return out_dir


def download_hf_dataset(repo_id: str, dest_dir: Path, max_rows: int = 2000) -> Path:
    from datasets import load_dataset

    out_dir = dest_dir / repo_id.replace("/", "__")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Fetching Hugging Face dataset '{repo_id}'...")
    ds = load_dataset(repo_id)
    for split_name, split_ds in ds.items():
        limit = min(len(split_ds), max_rows)
        subset = split_ds.select(range(limit))
        subset.to_parquet(str(out_dir / f"{split_name}.parquet"))
        print(f"[OK] Saved {split_name} ({limit} rows) -> {out_dir / f'{split_name}.parquet'}")
    return out_dir


def prepare_lrw_lrs_lip_features(
    source_video_root: Path,
    target_lip_dir: Path,
    holistic_model_path: Path,
    max_clips_per_word: int = 50,
) -> int:
    """Extract (15, 24) lip-landmark sequences from LRW/LRS2/LRS3 word video folders."""
    if not source_video_root.exists():
        raise FileNotFoundError(f"LRW/LRS source directory not found: {source_video_root}")

    extractor = HolisticExtractor(holistic_model_path, use_video_mode=False)
    saved = 0
    try:
        for word_dir in sorted([d for d in source_video_root.iterdir() if d.is_dir()]):
            label = word_dir.name
            out_word_dir = target_lip_dir / label
            out_word_dir.mkdir(parents=True, exist_ok=True)
            videos = list(word_dir.rglob("*.mp4"))[:max_clips_per_word]
            for vid_path in videos:
                cap = cv2.VideoCapture(str(vid_path))
                frames_feats: List[np.ndarray] = []
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    ext = extractor.extract(frame)
                    face_lms = ext.raw_result.face_landmarks if ext.raw_result else []
                    frames_feats.append(extract_lip_features(face_lms))
                cap.release()
                if len(frames_feats) < 5:
                    continue
                idx = np.linspace(0, len(frames_feats) - 1, LIP_SEQ_LEN).astype(int)
                seq = np.stack([frames_feats[i] for i in idx], axis=0).astype(np.float32)
                assert seq.shape == (LIP_SEQ_LEN, LIP_FEATURE_DIM)
                np.save(out_word_dir / f"{vid_path.stem}.npy", seq)
                saved += 1
    finally:
        extractor.close()
    print(f"[OK] Extracted {saved} lip-landmark sequences into {target_lip_dir}")
    return saved


def main() -> None:
    cfg = load_config()
    cfg.ensure_dirs()
    mp_dir = cfg.resolve(cfg.paths.artifacts_dir) / "mediapipe_models"
    data_dir = cfg.root_dir / "data"

    parser = argparse.ArgumentParser(description="SilentSpeak Dataset & Prebuilt Model Manager")
    parser.add_argument("--mediapipe", action="store_true", help="Download prebuilt MediaPipe .task models")
    parser.add_argument("--kaggle-slug", type=str, default=None, help="Kaggle dataset slug (owner/dataset)")
    parser.add_argument("--hf-dataset", type=str, default=None, help="Hugging Face dataset repo_id")
    parser.add_argument(
        "--prepare-lrw-dir", type=Path, default=None, help="Convert LRW/LRS clips to lip .npy"
    )
    parser.add_argument("--list-catalog", action="store_true", help="Show supported Kaggle/HF/LRW datasets")
    args = parser.parse_args()

    has_action = any([args.mediapipe, args.kaggle_slug, args.hf_dataset, args.prepare_lrw_dir])
    if args.list_catalog or not has_action:
        print("=== Recommended Kaggle Datasets ===")
        for k, slug in RECOMMENDED_KAGGLE_DATASETS.items():
            print(f"  {k}: --kaggle-slug {slug}")
        print(f"Kaggle credentials present: {has_kaggle_credentials()}")
        print("\n=== Recommended Hugging Face Datasets ===")
        for repo in RECOMMENDED_HF_DATASETS:
            print(f"  --hf-dataset {repo}")
        print("\n=== LRW / LRS2 / LRS3 Note ===")
        print(
            "  Official BBC/Oxford academic access required; "
            "extract clips and pass --prepare-lrw-dir <path>."
        )
        return

    if args.mediapipe:
        download_prebuilt_mediapipe(mp_dir)
    if args.kaggle_slug:
        download_kaggle_dataset(args.kaggle_slug, data_dir / "kaggle")
    if args.hf_dataset:
        download_hf_dataset(args.hf_dataset, data_dir / "huggingface")
    if args.prepare_lrw_dir:
        prepare_lrw_lrs_lip_features(
            args.prepare_lrw_dir,
            data_dir / "lip_raw",
            mp_dir / "holistic_landmarker.task",
        )


if __name__ == "__main__":
    main()
