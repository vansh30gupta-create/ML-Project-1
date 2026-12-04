"""Dataset collection helper for recording anonymous landmark sequences."""

from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
import numpy as np

from silentspeak.database import SilentSpeakDB
from silentspeak.features import RAW_FEATURE_DIM, SEQ_LEN
from silentspeak.sentence_builder import SentenceBuilder


class GestureSampleCollector:
    """Saves 30-frame landmark sequences as .npy files without storing video."""

    def __init__(
        self,
        raw_data_dir: Path | str,
        vocabulary_path: Path | str,
        db: Optional[SilentSpeakDB] = None,
        custom_vocabulary_path: Optional[Path | str] = None,
    ) -> None:
        self.raw_data_dir = Path(raw_data_dir)
        self.raw_data_dir.mkdir(parents=True, exist_ok=True)
        self.vocab = SentenceBuilder(
            vocabulary_path, custom_vocabulary_path=custom_vocabulary_path
        )
        self.db = db

    def save_sequence(
        self,
        label: str,
        sequence: np.ndarray,
        signer_code: str = "S01",
        domain: str = "General",
        phrase_text: Optional[str] = None,
        split: str = "train",
    ) -> Path:
        """Persist a single (30, 153) landmark sequence and register metadata."""
        arr = np.asarray(sequence, dtype=np.float32)
        if arr.shape != (SEQ_LEN, RAW_FEATURE_DIM):
            raise ValueError(
                f"Expected sequence shape ({SEQ_LEN}, {RAW_FEATURE_DIM}), got {arr.shape}"
            )

        clean_label = label.strip()
        if not clean_label:
            raise ValueError("Gesture label cannot be empty.")

        class_dir = self.raw_data_dir / clean_label
        class_dir.mkdir(parents=True, exist_ok=True)

        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        out_path = class_dir / f"{signer_code}_{stamp}.npy"
        np.save(out_path, arr)

        if clean_label not in self.vocab.list_vocabulary():
            self.vocab.register_custom_gesture(
                label=clean_label,
                phrase=phrase_text or clean_label,
                domain=domain,
            )

        if self.db is not None:
            self.db.upsert_gesture(
                label=clean_label,
                phrase_text=phrase_text or clean_label,
                domain=domain,
            )
            self.db.register_training_sample(
                label=clean_label,
                landmarks_file=str(out_path),
                signer_code=signer_code,
                split=split,
            )

        return out_path

    def count_samples(self, label: str) -> int:
        class_dir = self.raw_data_dir / label.strip()
        if not class_dir.exists():
            return 0
        return len(list(class_dir.glob("*.npy")))

    def list_class_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        if not self.raw_data_dir.exists():
            return counts
        for d in sorted(self.raw_data_dir.iterdir()):
            if d.is_dir():
                counts[d.name] = len(list(d.glob("*.npy")))
        return counts
