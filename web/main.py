"""Vercel-ready Flask web application for SilentSpeak (top-level `app`)."""

from __future__ import annotations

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

APP_NAME = os.environ.get("SILENTSPEAK_APP_NAME", "SilentSpeak Web")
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

MODEL_PATH = ARTIFACTS_DIR / "silentspeak_v2.onnx"
CLASSES_PATH = ARTIFACTS_DIR / "classes.json"
VOCAB_PATH = DATA_DIR / "vocabulary.json"

# Top-level Flask WSGI app required by Vercel @vercel/python
app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="/static")

_CLASSES: List[str] = (
    json.loads(CLASSES_PATH.read_text(encoding="utf-8")) if CLASSES_PATH.exists() else []
)
_SENTENCE_BUILDER = SentenceBuilderLite(VOCAB_PATH)
_MANIFEST: Dict[str, Any] = (
    json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    if MANIFEST_PATH.exists()
    else {"entries": [], "categories": ["All"], "summary": {}}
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


@app.route("/", methods=["GET"])
def index():
    return send_from_directory(str(STATIC_DIR), "index.html")


@app.route("/media/<path:filename>", methods=["GET"])
def serve_media(filename: str):
    return send_from_directory(str(MEDIA_DIR), filename)


@app.route("/api/health", methods=["GET"])
def api_health():
    return jsonify(
        {
            "status": "ok",
            "app_name": APP_NAME,
            "model_loaded": _SESSION is not None,
            "num_classes": len(_CLASSES),
            "total_directory_signs": len(_MANIFEST.get("entries", [])),
            "default_domain": DEFAULT_DOMAIN,
            "default_language": DEFAULT_LANGUAGE,
            "confidence_threshold": CONFIDENCE_THRESHOLD,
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


@app.route("/api/translate", methods=["POST"])
def api_translate():
    payload = request.get_json(silent=True) or {}
    tokens = payload.get("tokens") or []
    domain = str(payload.get("domain", DEFAULT_DOMAIN))
    language = str(payload.get("language", DEFAULT_LANGUAGE))
    if not isinstance(tokens, list):
        return jsonify({"error": "'tokens' must be a list of strings"}), 400
    phrase = _SENTENCE_BUILDER.translate(tokens, domain=domain, language=language)
    return jsonify({"tokens": tokens, "domain": domain, "language": language, "phrase": phrase})


@app.route("/api/predict", methods=["POST"])
def api_predict():
    if _SESSION is None or not _CLASSES:
        return jsonify({"error": "ONNX model bundle not loaded on server"}), 500

    payload = request.get_json(silent=True) or {}
    seq = payload.get("sequence")
    domain = str(payload.get("domain", DEFAULT_DOMAIN))
    language = str(payload.get("language", DEFAULT_LANGUAGE))
    mirror = bool(payload.get("mirror", False))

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
        if active_count < 5 or vel_hand < 0.0025:
            gated_idle = True

    if gated_idle:
        probs = np.full(len(_CLASSES), 1.0 / len(_CLASSES), dtype=np.float32)
    else:
        logits = _SESSION.run([_OUTPUT_NAME], {_INPUT_NAME: np.expand_dims(feat, axis=0)})[0]
        probs = _softmax(logits)[0]

    top_idx = np.argsort(probs)[::-1][:3]
    best_i = int(top_idx[0])
    best_label = _CLASSES[best_i]
    best_conf = float(probs[best_i])
    phrase = "" if gated_idle else _SENTENCE_BUILDER.translate([best_label], domain, language)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return jsonify(
        {
            "label": best_label,
            "confidence": round(best_conf, 4),
            "gated_idle": gated_idle,
            "confident": (not gated_idle) and best_conf >= CONFIDENCE_THRESHOLD,
            "phrase": phrase,
            "top3": [{"label": _CLASSES[int(i)], "confidence": round(float(probs[i]), 4)} for i in top_idx],
            "latency_ms": latency_ms,
        }
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "5000")), debug=False)
