"""Build validated Sign Directory manifest and real reference media from datasets.

Strict rules followed:
- Only includes trained classes from classes.json (36 dynamic words) and
  alphabet_classes.json (26 static A-Z classes) = 62 supported signs total.
- Excludes untrained staging folders (e.g. 'Bye', 'handsUp').
- Generates looping skeleton GIFs + 3-frame motion strips from real (30, 153)
  landmark .npy sequences in data/raw/ using accurate pose (0..8), left-hand
  (9..29), and right-hand (30..50) anatomy.
- Extracts real validation handcrop images for A-Z from ISL_handcrop/val/.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from silentspeak.config import load_config  # noqa: E402
from silentspeak.features import normalize as normalize_features  # noqa: E402
from silentspeak.model import ONNXGestureClassifier  # noqa: E402

DEFAULT_HANDCROP_VAL_DIR = Path(r"D:\ML Project\ISL Hand Gesture Dataset\ISL_handcrop\val")
DEFAULT_VIDEO_ROOT = Path(r"D:\ML Project")

# Verified against actual INCLUDE ISL corpus videos in D:\ML Project
ISL_INSTRUCTIONS: Dict[str, str] = {
    "Alright": "Raise both fists with thumbs pointing straight up in front of chest, then lower.",
    "Bank": "Hold left flat palm horizontal at chest height, place right flat palm across it, then release.",
    "City": (
        "Touch fingertips near right cheek, bring both curved hands together before face, then open outward."
    ),
    "Court": (
        "Raise both thumbs-up fists briefly at chest, then bring right fist/index downward toward front."
    ),
    "Good Morning": (
        "Pinch right fingertips near right temple, open fingers outward in a spread palm, then lower."
    ),
    "Good afternoon": (
        "Raise right open hand beside head, tap fingertips near right temple/cheek, then open and lower."
    ),
    "Good evening": (
        "Touch right hand gently to center chest, then raise right hand with open fingers beside chest."
    ),
    "Good night": (
        "Raise right open hand near temple/forehead, sweep downward while closing fingertips gently."
    ),
    "Ground": (
        "Spread both open hands outward at upper chest, then bring both flat palms together "
        "downward at waist."
    ),
    "Hello": (
        "Touch right flat hand lightly to forehead/temple, then wave right open palm outward to the side."
    ),
    "Hospital": (
        "Touch right hand across to upper left arm, then raise both flat open palms beside head/shoulders."
    ),
    "House": (
        "Touch fingertips of both flat hands overhead like a pitched roof, then sweep palms straight down."
    ),
    "How are you": (
        "Tap chest lightly with both flat hands, then sweep both open spread palms outward facing forward."
    ),
    "I": "Touch center of chest cleanly with right index finger/hand.",
    "India": "Tap closed right fist/knuckle lightly at center of forehead above eyebrows, then lower.",
    "Library": (
        "Tap right fingers near mouth/chin, touch both palms together at chest, then arch right hand outward."
    ),
    "Location": (
        "Hold left flat palm horizontal facing up while circling/pinching right fingers directly above it."
    ),
    "Market": (
        "Hold both open spread hands in front of waist/chest and alternate pulsing them outward together."
    ),
    "Office": (
        "Hold right hand beside shoulder in an 'O' handshape (thumb touching index tip, "
        "three fingers upright), pulse slightly, then lower."
    ),
    "Park": (
        "Bring both hands together at chest, then raise right hand with two extended fingers before lowering."
    ),
    "Pleased": "Place right flat palm on center chest and sweep smoothly upward toward chin, then lower.",
    "Restaurant": (
        "Touch right fingertips lightly near mouth/chin, then extend open hand forward at chest height."
    ),
    "School": "Bring both flat palms together vertically in prayer pose in front of chest/chin, then lower.",
    "Store or Shop": (
        "Hold both flat palms horizontal facing downward at chest width and extend slightly forward."
    ),
    "Street or Road": "Move both parallel flat palms forward and slightly downward together from mid-chest.",
    "Temple": "Bring both palms together briefly in prayer at chest, then arch both curved hands outward.",
    "Thank you": (
        "Touch fingertips lightly near chin/mouth, then extend both flat palms smoothly outward-forward."
    ),
    "Train Station": (
        "Tap right fingers lightly near mouth/chin, then sweep right arched hand in a high overhead arc."
    ),
    "University": (
        "Hold right hand at shoulder height with two upright fingers (U/V shape), pulse lightly, then lower."
    ),
    "he": "Tap right hand lightly near temple/brow, then sweep open right palm outward to the right side.",
    "it": "Extend right open flat palm cleanly outward horizontally to the right side at chest/waist height.",
    "she": (
        "Brush right fingertip lightly near nose/cheek, raise near temple, then open palm "
        "outward to the right."
    ),
    "they": "Sweep right arm widely outward to the right side in a clear horizontal arc.",
    "we": "Bring both hands together interlocking/touching at center chest, hold briefly, then lower.",
    "you": "Point right index finger straight forward toward the viewer at chest height.",
    "you (plural)": (
        "Raise right index finger at upper chest/shoulder and point cleanly forward toward listeners."
    ),
}

# Pose indices within landmarks 0..8 correspond to MediaPipe pose (0, 11, 12, 13, 14, 15, 16, 23, 24)
POSE_EDGES: Tuple[Tuple[int, int], ...] = (
    (1, 2),  # shoulders
    (1, 7),  # left torso
    (2, 8),  # right torso
    (7, 8),  # hips
    (1, 3),  # left upper arm
    (3, 5),  # left forearm
    (2, 4),  # right upper arm
    (4, 6),  # right forearm
)

HAND_EDGES: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    return slug or "sign"


def format_display_name(raw_name: str, model_type: str) -> str:
    if model_type == "static":
        return f"Letter {raw_name.upper()}"
    if raw_name == "I":
        return "I (Pronoun)"
    if raw_name == "you (plural)":
        return "You (Plural)"
    if raw_name in {"he", "she", "it", "we", "they", "you"}:
        return raw_name.capitalize()
    words = raw_name.split()
    out: List[str] = []
    for w in words:
        if w.lower() in {"or", "are"} and out:
            out.append(w.lower())
        else:
            out.append(w[:1].upper() + w[1:])
    return " ".join(out)


def _mirror_raw_sequence(arr: np.ndarray) -> np.ndarray:
    """Horizontally flip (30, 153) landmark sequence and swap L/R anatomy."""
    pts = arr.reshape(30, 51, 3).copy()
    nz = np.any(pts != 0.0, axis=-1)
    pts[nz, 0] = 1.0 - pts[nz, 0]
    pose_swap = ((1, 2), (3, 4), (5, 6), (7, 8))
    for a, b in pose_swap:
        pts[:, [a, b]] = pts[:, [b, a]]
    lh = pts[:, 9:30].copy()
    pts[:, 9:30] = pts[:, 30:51]
    pts[:, 30:51] = lh
    return pts.reshape(30, 153).astype(np.float32)


def _subcrop_sequence(arr: np.ndarray, span_ratio: float = 0.56) -> np.ndarray:
    """Resample central active portion to simulate 30fps live buffer window."""
    t_len = arr.shape[0]
    span = max(8, int(round(t_len * span_ratio)))
    start = max(0, (t_len - span) // 2)
    idx = np.linspace(start, min(t_len - 1, start + span - 1), t_len)
    lo = np.floor(idx).astype(int)
    hi = np.minimum(lo + 1, t_len - 1)
    alpha = (idx - lo)[:, None]
    return ((1.0 - alpha) * arr[lo] + alpha * arr[hi]).astype(np.float32)


def index_corpus_videos(video_root: Path) -> Dict[str, Dict[str, Path]]:
    """Index video paths keyed by lowercase parent folder name, then lowercase stem."""
    by_folder: Dict[str, Dict[str, Path]] = {}
    if not video_root.exists():
        return by_folder
    for ext in ("*.MOV", "*.mov", "*.mp4", "*.MP4"):
        for vpath in video_root.rglob(ext):
            fkey = vpath.parent.name.strip().lower()
            by_folder.setdefault(fkey, {})[vpath.stem.lower()] = vpath
    return by_folder


def find_corpus_video(
    class_name: str,
    npy_path: Path,
    video_index: Dict[str, Dict[str, Path]],
) -> Optional[Path]:
    """Match an .npy file strictly to its folder-suffix-matched source video."""
    stem = npy_path.stem.split("__", 1)[1].lower() if "__" in npy_path.stem else npy_path.stem.lower()
    suffix = f". {class_name.lower()}"
    for folder_key, stems in video_index.items():
        if folder_key.endswith(suffix) or folder_key == class_name.lower():
            if stem in stems:
                return stems[stem]
    return None


def select_best_npy_sample(
    class_name: str,
    class_dir: Path,
    video_index: Dict[str, Dict[str, Path]],
    clf: Optional[ONNXGestureClassifier] = None,
) -> Tuple[Path, int, int, int]:
    """Pick clean SESSION_* sample verified by model across orig, mirrored, and subcrop views."""
    all_files = sorted(class_dir.glob("*.npy"))
    if not all_files:
        raise FileNotFoundError(f"No .npy files in {class_dir}")

    session_files = [f for f in all_files if f.name.startswith("SESSION_")]
    candidates = session_files if session_files else all_files

    best_score = -1.0
    best_file = candidates[0]
    best_lh = 0
    best_rh = 0
    for f in candidates:
        arr = np.load(f)
        if arr.shape != (30, 153):
            continue
        pts = arr.reshape(30, 51, 3)
        lh = int(np.any(pts[:, 9:30] != 0, axis=(1, 2)).sum())
        rh = int(np.any(pts[:, 30:51] != 0, axis=(1, 2)).sum())
        motion = 0.0
        for offset in (9, 30):
            wrist = pts[:, offset, :2]
            valid = np.any(wrist != 0, axis=-1)
            pair_ok = valid[:-1] & valid[1:]
            if np.any(pair_ok):
                diffs = np.linalg.norm(wrist[1:][pair_ok] - wrist[:-1][pair_ok], axis=-1)
                motion += float(diffs.sum())
        nz = pts[:, :, :2][np.any(pts != 0, axis=-1)]
        in_frame_bonus = 15.0 if (nz.size > 0 and nz.min() >= 0.0 and nz.max() <= 1.0) else 0.0
        video_bonus = 25.0 if find_corpus_video(class_name, f, video_index) is not None else 0.0

        model_bonus = 0.0
        if clf is not None:
            preds = []
            for variant in (arr, _mirror_raw_sequence(arr), _subcrop_sequence(arr)):
                eng = normalize_features(variant)
                lbl, conf, _ = clf.predict(eng)
                preds.append((lbl == class_name, conf))
            ok_cnt = sum(1 for ok, _ in preds if ok)
            avg_conf = float(sum(c if ok else 0.0 for ok, c in preds) / 3.0)
            model_bonus = ok_cnt * 40.0 + avg_conf * 20.0

        score = float(lh + rh) + min(motion, 3.0) * 6.0 + in_frame_bonus + video_bonus + model_bonus
        if score > best_score:
            best_score = score
            best_file = f
            best_lh = lh
            best_rh = rh
    return best_file, len(all_files), best_lh, best_rh


def _compute_sequence_bounds(pts_seq: np.ndarray) -> Tuple[float, float, float]:
    """Compute isotropic crop box over upper body (0..6) and hands (9..50)."""
    focus_idx = list(range(0, 7)) + list(range(9, 51))
    focus_pts = pts_seq[:, focus_idx, :]
    xy = focus_pts[:, :, :2]
    valid = np.any(focus_pts != 0.0, axis=-1)
    if not np.any(valid):
        return 0.5, 0.5, 1.0
    pts_valid = xy[valid]
    x_min, y_min = float(pts_valid[:, 0].min()), float(pts_valid[:, 1].min())
    x_max, y_max = float(pts_valid[:, 0].max()), float(pts_valid[:, 1].max())
    cx = 0.5 * (x_min + x_max)
    cy = 0.5 * (y_min + y_max)
    span = max(x_max - x_min, y_max - y_min, 0.25) * 1.18
    return cx, cy, span


def _project_point(
    pt: np.ndarray,
    cx: float,
    cy: float,
    span: float,
    width: int,
    height: int,
    pad: int = 12,
) -> Optional[Tuple[float, float]]:
    if not np.any(pt != 0.0):
        return None
    scale = min(width - 2 * pad, height - 2 * pad) / max(span, 1e-4)
    px = width * 0.5 + (float(pt[0]) - cx) * scale
    py = height * 0.5 + (float(pt[1]) - cy) * scale
    return px, py


def render_skeleton_frame(
    pts_seq: np.ndarray,
    frame_idx: int,
    bounds: Tuple[float, float, float],
    width: int = 240,
    height: int = 168,
    label_tag: Optional[str] = None,
) -> Image.Image:
    """Render one real landmark frame with upper-body pose and both hands."""
    cx, cy, span = bounds
    img = Image.new("RGB", (width, height), (15, 23, 42))
    draw = ImageDraw.Draw(img)
    pts = pts_seq[frame_idx]

    # Subtle consecutive-frame wrist motion trails up to current frame (never across gaps)
    for wrist_idx, trail_col in ((9, (28, 95, 130)), (30, (22, 108, 86))):
        for t in range(1, frame_idx + 1):
            p0 = _project_point(pts_seq[t - 1, wrist_idx], cx, cy, span, width, height)
            p1 = _project_point(pts_seq[t, wrist_idx], cx, cy, span, width, height)
            if p0 is not None and p1 is not None:
                draw.line([p0, p1], fill=trail_col, width=2)

    # Pose bones (indices 0..8)
    pose_pts = [_project_point(pts[i], cx, cy, span, width, height) for i in range(9)]
    for a, b in POSE_EDGES:
        if pose_pts[a] is not None and pose_pts[b] is not None:
            draw.line([pose_pts[a], pose_pts[b]], fill=(71, 85, 105), width=2)
    if pose_pts[0] is not None:
        hx, hy = pose_pts[0]
        draw.ellipse([hx - 6, hy - 6, hx + 6, hy + 6], outline=(148, 163, 184), width=2)

    # Hands: left hand (9..29, cyan), right hand (30..50, emerald)
    hand_specs = (
        (9, (56, 189, 248), (186, 230, 253)),
        (30, (52, 211, 153), (167, 243, 208)),
    )
    for offset, edge_col, joint_col in hand_specs:
        hand_pts = [_project_point(pts[offset + k], cx, cy, span, width, height) for k in range(21)]
        for a, b in HAND_EDGES:
            if hand_pts[a] is not None and hand_pts[b] is not None:
                draw.line([hand_pts[a], hand_pts[b]], fill=edge_col, width=2)
        for p in hand_pts:
            if p is not None:
                x, y = p
                draw.ellipse([x - 2, y - 2, x + 2, y + 2], fill=joint_col)

    # Subtle bottom frame bar
    prog_w = int((width - 16) * (frame_idx + 1) / max(1, len(pts_seq)))
    draw.rectangle([8, height - 6, width - 8, height - 3], fill=(30, 41, 59))
    draw.rectangle([8, height - 6, 8 + prog_w, height - 3], fill=(56, 189, 248))

    if label_tag:
        draw.text((8, 6), label_tag, fill=(148, 163, 184))
    return img


def save_dynamic_media(
    npy_path: Path,
    gif_path: Path,
    strip_path: Path,
) -> None:
    arr = np.load(npy_path)
    pts_seq = arr.reshape(30, 51, 3)
    bounds = _compute_sequence_bounds(pts_seq)

    gif_frames = [
        render_skeleton_frame(pts_seq, t, bounds, width=240, height=168, label_tag=f"{t + 1:02d}/30")
        for t in range(30)
    ]
    gif_frames[0].save(
        gif_path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=80,
        loop=0,
        optimize=True,
    )

    # 3-frame motion strip: Start (frame 4), Mid (frame 15), End (frame 25)
    key_indices = (3, 14, 25)
    tags = ("Start", "Mid", "End")
    panel_w, panel_h = 124, 118
    gap = 4
    strip = Image.new("RGB", (panel_w * 3 + gap * 2, panel_h), (11, 18, 32))
    for i, (t_idx, tag) in enumerate(zip(key_indices, tags)):
        panel = render_skeleton_frame(
            pts_seq, t_idx, bounds, width=panel_w, height=panel_h, label_tag=tag
        )
        strip.paste(panel, (i * (panel_w + gap), 0))
    strip.save(strip_path, format="PNG", optimize=True)


def _crop_video_frame(
    frame_bgr: np.ndarray,
    out_w: int,
    out_h: int,
    label_tag: Optional[str] = None,
    progress: Optional[float] = None,
) -> Image.Image:
    """Crop upper torso + hands cleanly to target aspect and return PIL Image."""
    h, w = frame_bgr.shape[:2]
    y0 = int(0.02 * h)
    y1 = int(0.75 * h)
    crop_h = max(1, y1 - y0)
    crop_w = min(w, int(round(crop_h * (out_w / float(out_h)))))
    x0 = max(0, (w - crop_w) // 2)
    roi = cv2.cvtColor(frame_bgr[y0:y1, x0:x0 + crop_w], cv2.COLOR_BGR2RGB)
    img = Image.fromarray(roi).resize((out_w, out_h), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(img)
    if label_tag:
        draw.rectangle([4, 4, 4 + len(label_tag) * 7 + 8, 20], fill=(15, 23, 42))
        draw.text((8, 6), label_tag, fill=(226, 232, 240))
    if progress is not None:
        prog_w = int((out_w - 16) * max(0.0, min(1.0, progress)))
        draw.rectangle([8, out_h - 6, out_w - 8, out_h - 3], fill=(30, 41, 59))
        draw.rectangle([8, out_h - 6, 8 + prog_w, out_h - 3], fill=(56, 189, 248))
    return img


def save_video_dynamic_media(
    video_path: Path,
    gif_path: Path,
    strip_path: Path,
) -> bool:
    """Render looping GIF and 3-frame strip directly from the real ISL source video."""
    cap = cv2.VideoCapture(str(video_path))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if n_frames <= 0:
        cap.release()
        return False

    start_f = int(0.12 * n_frames)
    end_f = max(start_f + 1, int(0.88 * n_frames))
    gif_indices = np.linspace(start_f, end_f, 20).astype(int)
    gif_frames: List[Image.Image] = []
    for i, f_idx in enumerate(gif_indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f_idx))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        gif_frames.append(
            _crop_video_frame(
                frame,
                out_w=240,
                out_h=168,
                label_tag=f"{i + 1:02d}/20",
                progress=(i + 1) / float(len(gif_indices)),
            )
        )

    if not gif_frames:
        cap.release()
        return False

    gif_frames[0].save(
        gif_path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=100,
        loop=0,
        optimize=True,
    )

    # 3-frame motion strip covering Start, Mid (peak), End of sign
    key_indices = (
        int(0.32 * n_frames),
        int(0.50 * n_frames),
        int(0.68 * n_frames),
    )
    tags = ("Start", "Mid", "End")
    panel_w, panel_h = 124, 118
    gap = 4
    strip = Image.new("RGB", (panel_w * 3 + gap * 2, panel_h), (11, 18, 32))
    for i, (f_idx, tag) in enumerate(zip(key_indices, tags)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(min(max(0, f_idx), n_frames - 1)))
        ok, frame = cap.read()
        if ok and frame is not None:
            panel = _crop_video_frame(frame, out_w=panel_w, out_h=panel_h, label_tag=tag)
            strip.paste(panel, (i * (panel_w + gap), 0))
    cap.release()
    strip.save(strip_path, format="PNG", optimize=True)
    return True


def build_sign_directory(
    handcrop_val_dir: Path = DEFAULT_HANDCROP_VAL_DIR,
    video_root: Path = DEFAULT_VIDEO_ROOT,
) -> Dict[str, Any]:
    cfg = load_config()
    root = cfg.root_dir
    models_dir = root / "artifacts" / "models"
    raw_dir = cfg.resolve(cfg.paths.raw_data_dir)
    manifest_path = root / "data" / "sign_directory" / "manifest.json"
    media_dir = root / "data" / "sign_directory" / "media"
    media_dir.mkdir(parents=True, exist_ok=True)

    word_classes: List[str] = json.loads((models_dir / "classes.json").read_text(encoding="utf-8"))
    alpha_classes: List[str] = json.loads(
        (models_dir / "alphabet_classes.json").read_text(encoding="utf-8")
    )

    active_model_path = cfg.resolve(cfg.inference.model_path)
    clf: Optional[ONNXGestureClassifier] = None
    if active_model_path.exists():
        clf = ONNXGestureClassifier(
            onnx_path=active_model_path,
            classes_path=cfg.resolve(cfg.inference.classes_path),
        )

    video_index = index_corpus_videos(video_root)

    # Preserve existing human-curated metadata where class exists in trained vocabulary
    existing_word_meta: Dict[str, Dict[str, Any]] = {}
    existing_alpha_meta: Dict[str, Dict[str, Any]] = {}
    categories = ["All", "Greetings", "Bank", "Hospital", "Court", "Places & Daily", "A-Z"]
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(old.get("categories"), list) and old["categories"]:
            categories = list(old["categories"])
        for entry in old.get("entries", []):
            if entry.get("category") == "A-Z":
                existing_alpha_meta[entry["word"]] = entry
            else:
                existing_word_meta[entry["word"]] = entry

    valid_word_set = set(word_classes)
    valid_alpha_set = set(alpha_classes)

    entries: List[Dict[str, Any]] = []
    dynamic_count = 0
    static_count = 0
    video_backed_count = 0

    # 1. Dynamic Word / Phrase Classes (36)
    for idx, cls_name in enumerate(word_classes):
        old_meta = existing_word_meta.get(cls_name, {})
        slug = _slugify(cls_name)
        gif_rel = f"media/word_{idx:02d}_{slug}.gif"
        strip_rel = f"media/word_{idx:02d}_{slug}_strip.png"
        best_npy, total_npy, lh_cnt, rh_cnt = select_best_npy_sample(
            cls_name,
            raw_dir / cls_name,
            video_index=video_index,
            clf=clf,
        )
        vpath = find_corpus_video(cls_name, best_npy, video_index)
        used_video = False
        if vpath is not None:
            used_video = save_video_dynamic_media(
                vpath, media_dir.parent / gif_rel, media_dir.parent / strip_rel
            )
        if not used_video:
            save_dynamic_media(best_npy, media_dir.parent / gif_rel, media_dir.parent / strip_rel)
        else:
            video_backed_count += 1
        dynamic_count += 1

        raw_rel = [r for r in old_meta.get("related", []) if r in valid_word_set and r != cls_name]
        instruction = ISL_INSTRUCTIONS.get(
            cls_name,
            old_meta.get(
                "instruction",
                f"Perform the dynamic ISL sign for '{cls_name}' in front of the camera.",
            ),
        )
        entries.append(
            {
                "id": f"word:{idx:02d}:{cls_name}",
                "word": cls_name,
                "class_name": cls_name,
                "display_name": format_display_name(cls_name, "dynamic"),
                "model_type": "dynamic",
                "model_name": active_model_path.name,
                "class_index": idx,
                "category": old_meta.get("category", "Places & Daily"),
                "situations": old_meta.get("situations", ["General"]),
                "media": gif_rel,
                "thumbnail": strip_rel,
                "instruction": instruction,
                "related": raw_rel,
                "sample_count": int(total_npy),
                "source_sample": f"data/raw/{cls_name}/{best_npy.name}",
                "source_video": (
                    f"{vpath.parent.name}/{vpath.name}" if used_video and vpath is not None else ""
                ),
                "hand_frames_in_preview": {"left": int(lh_cnt), "right": int(rh_cnt)},
            }
        )

    # 2. Static A-Z Alphabet Classes (26)
    handcrop_train_dir = handcrop_val_dir.parent / "train"
    for idx, letter in enumerate(alpha_classes):
        old_meta = existing_alpha_meta.get(letter, {})
        png_rel = f"media/alpha_{idx:02d}_{letter.lower()}.png"
        val_dir = handcrop_val_dir / letter
        val_imgs = sorted(
            [p for p in val_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        )
        if not val_imgs:
            raise FileNotFoundError(f"No validation images in {val_dir}")
        chosen_img = val_imgs[len(val_imgs) // 2]
        with Image.open(chosen_img) as im:
            im.convert("RGB").save(media_dir.parent / png_rel, format="PNG", optimize=True)
        static_count += 1

        tr_dir = handcrop_train_dir / letter
        tr_cnt = len(list(tr_dir.glob("*"))) if tr_dir.exists() else 0
        raw_rel = [r for r in old_meta.get("related", []) if r in valid_alpha_set and r != letter]
        entries.append(
            {
                "id": f"alpha:{idx:02d}:{letter}",
                "word": letter,
                "class_name": letter,
                "display_name": format_display_name(letter, "static"),
                "model_type": "static",
                "model_name": "silentspeak_alphabet.onnx",
                "class_index": idx,
                "category": "A-Z",
                "situations": old_meta.get("situations", ["General", "Hospital", "Bank", "Court"]),
                "media": png_rel,
                "thumbnail": png_rel,
                "instruction": old_meta.get(
                    "instruction",
                    f"Hold the static ISL handshape for letter '{letter}' steady inside the frame.",
                ),
                "related": raw_rel,
                "sample_count": int(tr_cnt + len(val_imgs)),
                "train_samples": int(tr_cnt),
                "val_samples": int(len(val_imgs)),
                "source_sample": f"ISL_handcrop/val/{letter}/{chosen_img.name}",
            }
        )

    payload = {
        "version": "2.0",
        "categories": categories,
        "excluded_untrained_classes": ["Bye", "handsUp"],
        "summary": {
            "total_supported_classes": len(entries),
            "dynamic_word_classes": dynamic_count,
            "video_backed_dynamic_classes": video_backed_count,
            "static_alphabet_classes": static_count,
        },
        "entries": entries,
    }
    manifest_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload["summary"]


if __name__ == "__main__":
    summary = build_sign_directory()
    print(json.dumps(summary, indent=2))
