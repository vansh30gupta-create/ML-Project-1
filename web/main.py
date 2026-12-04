"""Vercel-ready Flask web application mirroring SilentSpeak desktop features."""

from __future__ import annotations

import base64
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import onnxruntime as ort
from flask import Flask, jsonify, request, send_from_directory

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from features_lite import SEQ_LEN, mirror_raw_sequence, normalize  # noqa: E402
from sentence_builder_lite import SentenceBuilderLite  # noqa: E402

APP_NAME = os.environ.get("SILENTSPEAK_APP_NAME", "SilentSpeak")
DEFAULT_DOMAIN = os.environ.get("SILENTSPEAK_DEFAULT_DOMAIN", "General")
if DEFAULT_DOMAIN not in SentenceBuilderLite.SUPPORTED_DOMAINS:
    DEFAULT_DOMAIN = "General"
DEFAULT_LANGUAGE = os.environ.get("SILENTSPEAK_DEFAULT_LANGUAGE", "en")
if DEFAULT_LANGUAGE not in ("en", "hi"):
    DEFAULT_LANGUAGE = "en"
CONFIDENCE_THRESHOLD = float(os.environ.get("SILENTSPEAK_CONFIDENCE_THRESHOLD", "0.50"))

STATIC_DIR = BASE_DIR / "static"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
DATA_DIR = BASE_DIR / "data"
MEDIA_DIR = DATA_DIR / "sign_directory" / "media"
MANIFEST_PATH = DATA_DIR / "sign_directory" / "manifest.json"
DEMO_SAMPLES_PATH = DATA_DIR / "demo_samples.json"

MODEL_PATH = ARTIFACTS_DIR / "silentspeak_v2.onnx"
CLASSES_PATH = ARTIFACTS_DIR / "classes.json"
ALPHA_MODEL_PATH = ARTIFACTS_DIR / "silentspeak_alphabet.onnx"
ALPHA_CLASSES_PATH = ARTIFACTS_DIR / "alphabet_classes.json"
VOCAB_PATH = DATA_DIR / "vocabulary.json"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

# Top-level Flask WSGI app required by Vercel @vercel/python
app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="/static")

_CLASSES: List[str] = (
    json.loads(CLASSES_PATH.read_text(encoding="utf-8")) if CLASSES_PATH.exists() else []
)
_ALPHA_CLASSES: List[str] = (
    json.loads(ALPHA_CLASSES_PATH.read_text(encoding="utf-8")) if ALPHA_CLASSES_PATH.exists() else []
)
_SENTENCE_BUILDER = SentenceBuilderLite(VOCAB_PATH)
_MANIFEST: Dict[str, Any] = (
    json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if MANIFEST_PATH.exists()
    else {"entries": [], "categories": ["All"], "summary": {}}
)
_DEMO_SAMPLES: Dict[str, Any] = (
    json.loads(DEMO_SAMPLES_PATH.read_text(encoding="utf-8")) if DEMO_SAMPLES_PATH.exists() else {}
)

_SESS_OPTS = ort.SessionOptions()
_SESS_OPTS.intra_op_num_threads = 1
_SESS_OPTS.inter_op_num_threads = 1

_SESSION = (
    ort.InferenceSession(str(MODEL_PATH), sess_options=_SESS_OPTS, providers=["CPUExecutionProvider"])
    if MODEL_PATH.exists()
    else None
)
_INPUT_NAME = _SESSION.get_inputs()[0].name if _SESSION is not None else ""
_OUTPUT_NAME = _SESSION.get_outputs()[0].name if _SESSION is not None else ""

_ALPHA_SESSION = (
    ort.InferenceSession(
        str(ALPHA_MODEL_PATH), sess_options=_SESS_OPTS, providers=["CPUExecutionProvider"]
    )
    if ALPHA_MODEL_PATH.exists()
    else None
)
_ALPHA_INPUT_NAME = _ALPHA_SESSION.get_inputs()[0].name if _ALPHA_SESSION is not None else ""
_ALPHA_OUTPUT_NAME = _ALPHA_SESSION.get_outputs()[0].name if _ALPHA_SESSION is not None else ""


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def _resample_to_seq_len(arr: np.ndarray) -> np.ndarray:
    t_len = arr.shape[0]
    if t_len == SEQ_LEN:
        return arr
    if t_len < SEQ_LEN:
        pad = np.repeat(arr[-1:], SEQ_LEN - t_len, axis=0)
        return np.concatenate([arr, pad], axis=0)
    idx = np.linspace(0, t_len - 1, SEQ_LEN, dtype=int)
    return arr[idx]


def _match_custom_signs(feat: np.ndarray, custom_signs: List[Dict[str, Any]]) -> tuple[str, float]:
    """Compare live normalized (30, 454) tensor against Admin-recorded custom sign prototypes."""
    if not custom_signs:
        return "", 0.0
    live_vec = feat.mean(axis=0)
    live_norm = float(np.linalg.norm(live_vec))
    if live_norm < 1e-6:
        return "", 0.0
    best_lbl = ""
    best_sim = 0.0
    for item in custom_signs:
        lbl = str(item.get("label", "")).strip()
        proto = item.get("prototype")
        if not lbl or not isinstance(proto, list) or len(proto) != 454:
            continue
        p_vec = np.asarray(proto, dtype=np.float32)
        p_norm = float(np.linalg.norm(p_vec))
        if p_norm < 1e-6:
            continue
        sim = float(np.dot(live_vec, p_vec) / (live_norm * p_norm))
        if sim > best_sim:
            best_sim = sim
            best_lbl = lbl
    # Map cosine similarity [0.78 .. 0.98] -> confidence [0.55 .. 0.96]
    if best_sim >= 0.84:
        conf = min(0.97, 0.55 + (best_sim - 0.84) * 3.0)
        return best_lbl, float(conf)
    return "", 0.0


@app.route("/", methods=["GET"])
def index():
    return send_from_directory(str(STATIC_DIR), "index.html")


@app.route("/media/<path:filename>", methods=["GET"])
def serve_media(filename: str):
    return send_from_directory(str(MEDIA_DIR), filename)


@app.route("/artifacts/holistic_landmarker.task", methods=["GET"])
def serve_holistic_model():
    return send_from_directory(str(ARTIFACTS_DIR), "holistic_landmarker.task", max_age=86400)


@app.route("/api/health", methods=["GET"])
def api_health():
    return jsonify(
        {
            "status": "ok",
            "app_name": APP_NAME,
            "model_loaded": _SESSION is not None,
            "alphabet_loaded": _ALPHA_SESSION is not None,
            "num_classes": len(_CLASSES),
            "num_alphabet_classes": len(_ALPHA_CLASSES),
            "total_directory_signs": len(_MANIFEST.get("entries", [])),
            "default_domain": DEFAULT_DOMAIN,
            "default_language": DEFAULT_LANGUAGE,
            "confidence_threshold": CONFIDENCE_THRESHOLD,
            "demo_words": sorted(_DEMO_SAMPLES.keys()),
        }
    )


@app.route("/api/signs", methods=["GET"])
def api_signs():
    domain = request.args.get("domain", DEFAULT_DOMAIN)
    language = request.args.get("language", DEFAULT_LANGUAGE)
    enriched = []
    for entry in _MANIFEST.get("entries", []):
        item = dict(entry)
        if entry.get("model_type") == "dynamic":
            item["phrase_en"] = _SENTENCE_BUILDER.translate([entry["word"]], domain, "en")
            item["phrase_hi"] = _SENTENCE_BUILDER.translate([entry["word"]], domain, "hi")
            item["active_phrase"] = _SENTENCE_BUILDER.translate([entry["word"]], domain, language)
        else:
            item["phrase_en"] = entry.get("display_name", entry.get("word", ""))
            item["phrase_hi"] = entry.get("display_name", entry.get("word", ""))
            item["active_phrase"] = item["phrase_en"]
        enriched.append(item)

    return jsonify(
        {
            "categories": _MANIFEST.get("categories", ["All"]),
            "summary": _MANIFEST.get("summary", {}),
            "classes": _CLASSES,
            "entries": enriched,
        }
    )


@app.route("/api/demo_sample/<word>", methods=["GET"])
def api_demo_sample(word: str):
    seq = _DEMO_SAMPLES.get(word)
    if seq is None:
        return jsonify({"error": f"No demo sample for '{word}'"}), 404
    return jsonify({"word": word, "sequence": seq})


@app.route("/api/translate", methods=["POST"])
def api_translate():
    payload = request.get_json(silent=True) or {}
    tokens = payload.get("tokens") or []
    domain = str(payload.get("domain", DEFAULT_DOMAIN))
    language = str(payload.get("language", DEFAULT_LANGUAGE))
    custom_phrases = payload.get("custom_phrases") or {}
    if not isinstance(tokens, list):
        return jsonify({"error": "'tokens' must be a list of strings"}), 400
    last = str(tokens[-1]).strip() if tokens else ""
    if last and isinstance(custom_phrases, dict) and last in custom_phrases:
        phrase = str(custom_phrases[last])
    else:
        phrase = _SENTENCE_BUILDER.translate(tokens, domain=domain, language=language)
    return jsonify({"tokens": tokens, "domain": domain, "language": language, "phrase": phrase})


@app.route("/api/train_custom", methods=["POST"])
def api_train_custom():
    """Build a normalized 454-dim prototype from Admin-recorded (30, 153) bursts."""
    payload = request.get_json(silent=True) or {}
    label = str(payload.get("label", "")).strip()
    samples = payload.get("samples") or []
    if not label or not isinstance(samples, list) or not samples:
        return jsonify({"error": "Label and at least 1 recorded sample are required"}), 400
    feats = []
    for seq in samples:
        arr = _resample_to_seq_len(np.asarray(seq, dtype=np.float32))
        if arr.ndim == 2 and arr.shape[1] in (153, 258):
            feats.append(normalize(arr).mean(axis=0))
    if not feats:
        return jsonify({"error": "No valid (T, 153) samples provided"}), 400
    proto = np.mean(np.stack(feats, axis=0), axis=0).astype(np.float32)
    return jsonify({"label": label, "sample_count": len(feats), "prototype": np.round(proto, 5).tolist()})


@app.route("/api/predict", methods=["POST"])
def api_predict():
    if _SESSION is None or not _CLASSES:
        return jsonify({"error": "Dynamic ONNX model bundle not loaded on server"}), 500

    payload = request.get_json(silent=True) or {}
    seq = payload.get("sequence")
    domain = str(payload.get("domain", DEFAULT_DOMAIN))
    language = str(payload.get("language", DEFAULT_LANGUAGE))
    mirror = bool(payload.get("mirror", False))
    threshold = float(payload.get("threshold", CONFIDENCE_THRESHOLD))
    lip_boost = bool(payload.get("lip_articulating", False))
    custom_signs = payload.get("custom_signs") or []

    if not isinstance(seq, list) or not seq:
        return jsonify({"error": "'sequence' must be a non-empty list of landmark vectors"}), 400

    try:
        arr = np.asarray(seq, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        return jsonify({"error": f"Invalid numeric sequence: {exc}"}), 400

    if arr.ndim != 2 or arr.shape[1] not in (153, 258, 454):
        return jsonify({"error": f"Expected (T, 153|258|454) shape, got {list(arr.shape)}"}), 400

    t0 = time.perf_counter()
    arr = _resample_to_seq_len(arr)
    if arr.shape[1] in (153, 258):
        if mirror and arr.shape[1] == 153:
            arr = mirror_raw_sequence(arr)
        feat = normalize(arr)
    else:
        feat = arr

    flags = feat[:, 299:301]
    gated_idle = False
    if bool(np.all((flags == 0.0) | (flags == 1.0))):
        active = (flags[:, 0] > 0.5) | (flags[:, 1] > 0.5)
        active_count = int(active.sum())
        vel_hand = float(np.abs(feat[active, 328:454]).mean()) if active_count > 0 else 0.0
        if active_count < 5 or vel_hand < 0.0020:
            gated_idle = True

    if gated_idle:
        probs = np.full(len(_CLASSES), 1.0 / len(_CLASSES), dtype=np.float32)
        c_lbl, c_conf = "", 0.0
    else:
        logits = _SESSION.run([_OUTPUT_NAME], {_INPUT_NAME: np.expand_dims(feat, axis=0)})[0]
        probs = _softmax(logits)[0]
        if lip_boost:
            top_k = int(np.argmax(probs))
            probs[top_k] = probs[top_k] + 0.04
            probs = probs / np.sum(probs)
        c_lbl, c_conf = _match_custom_signs(feat, custom_signs)

    top_idx = np.argsort(probs)[::-1][:3]
    best_i = int(top_idx[0])
    second_conf = float(probs[int(top_idx[1])]) if len(top_idx) > 1 else 0.0
    best_label = _CLASSES[best_i]
    best_conf = float(probs[best_i])

    if c_lbl and c_conf > best_conf:
        best_label = c_lbl
        best_conf = c_conf
        phrase = str(next((x.get("phrase") or c_lbl for x in custom_signs if x.get("label") == c_lbl), c_lbl))
        confident = best_conf >= threshold
    else:
        confident = (not gated_idle) and best_conf >= threshold and (best_conf - second_conf) >= 0.08
        phrase = "" if gated_idle else _SENTENCE_BUILDER.translate([best_label], domain, language)

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return jsonify(
        {
            "label": best_label,
            "confidence": round(best_conf, 4),
            "gated_idle": gated_idle,
            "confident": confident,
            "phrase": phrase,
            "probs": [round(float(x), 4) for x in probs],
            "classes": _CLASSES,
            "top3": [{"label": _CLASSES[int(i)], "confidence": round(float(probs[i]), 4)} for i in top_idx],
            "latency_ms": latency_ms,
        }
    )


@app.route("/api/predict_alphabet", methods=["POST"])
def api_predict_alphabet():
    if _ALPHA_SESSION is None or not _ALPHA_CLASSES:
        return jsonify({"error": "Alphabet ONNX model not loaded on server"}), 500

    payload = request.get_json(silent=True) or {}
    rgb_b64 = payload.get("rgb_b64")
    if not isinstance(rgb_b64, str) or not rgb_b64:
        return jsonify({"error": "'rgb_b64' (base64 128x128x3 uint8 RGB) is required"}), 400

    try:
        raw = base64.b64decode(rgb_b64)
        img = np.frombuffer(raw, dtype=np.uint8)
        if img.size != 128 * 128 * 3:
            return jsonify({"error": f"Expected 49152 RGB bytes, got {img.size}"}), 400
        rgb = img.reshape(128, 128, 3).astype(np.float32) / 255.0
    except Exception as exc:
        return jsonify({"error": f"Invalid image buffer: {exc}"}), 400

    t0 = time.perf_counter()
    chw = np.transpose(rgb, (2, 0, 1))[None, ...]
    tensor = ((chw - IMAGENET_MEAN) / IMAGENET_STD).astype(np.float32)
    logits = _ALPHA_SESSION.run([_ALPHA_OUTPUT_NAME], {_ALPHA_INPUT_NAME: tensor})[0]
    probs = _softmax(logits)[0]
    top_idx = np.argsort(probs)[::-1][:3]
    best_i = int(top_idx[0])
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return jsonify(
        {
            "letter": _ALPHA_CLASSES[best_i],
            "confidence": round(float(probs[best_i]), 4),
            "top3": [
                {"letter": _ALPHA_CLASSES[int(i)], "confidence": round(float(probs[i]), 4)} for i in top_idx
            ],
            "latency_ms": latency_ms,
        }
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "5000")), debug=False)
