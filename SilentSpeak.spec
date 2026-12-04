# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller one-folder spec for SilentSpeak (offline CPU runtime only)."""

import os
from pathlib import Path
from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
)

PROJECT_ROOT = Path(SPECPATH).resolve()
DEBUG_BUILD = os.environ.get("SILENTSPEAK_DEBUG", "0") == "1"
APP_NAME = "SilentSpeak_Debug" if DEBUG_BUILD else "SilentSpeak"
ICON_PATH = PROJECT_ROOT / "silentspeak" / "assets" / "app.ico"
VERSION_INFO_PATH = PROJECT_ROOT / "packaging" / "version_info.txt"

# Bundle active runtime models and assets; exclude legacy checkpoints.
datas = [
    (str(PROJECT_ROOT / "config.yaml"), "."),
    (str(PROJECT_ROOT / "LICENSE"), "."),
    (str(PROJECT_ROOT / "THIRD_PARTY_NOTICES.txt"), "."),
    (str(PROJECT_ROOT / "data" / "vocabulary.json"), "data"),
    (str(PROJECT_ROOT / "data" / "sign_directory" / "manifest.json"), "data/sign_directory"),
    (str(PROJECT_ROOT / "data" / "sign_directory" / "media"), "data/sign_directory/media"),
    (str(PROJECT_ROOT / "silentspeak" / "assets"), "silentspeak/assets"),
    (str(PROJECT_ROOT / "artifacts" / "model_info.json"), "artifacts"),
    (str(PROJECT_ROOT / "artifacts" / "models" / "silentspeak_v2.onnx"), "artifacts/models"),
    (str(PROJECT_ROOT / "artifacts" / "models" / "silentspeak_v2.meta.json"), "artifacts/models"),
    (str(PROJECT_ROOT / "artifacts" / "models" / "classes.json"), "artifacts/models"),
    (str(PROJECT_ROOT / "artifacts" / "models" / "silentspeak_alphabet.onnx"), "artifacts/models"),
    (str(PROJECT_ROOT / "artifacts" / "models" / "alphabet_classes.json"), "artifacts/models"),
    (str(PROJECT_ROOT / "artifacts" / "models" / "silentspeak_lipcue.onnx"), "artifacts/models"),
    (str(PROJECT_ROOT / "artifacts" / "models" / "lipcue_classes.json"), "artifacts/models"),
    (
        str(PROJECT_ROOT / "artifacts" / "mediapipe_models" / "holistic_landmarker.task"),
        "artifacts/mediapipe_models",
    ),
    (
        str(PROJECT_ROOT / "artifacts" / "mediapipe_models" / "gesture_recognizer.task"),
        "artifacts/mediapipe_models",
    ),
    (str(PROJECT_ROOT / "artifacts" / "tts" / "hindi"), "artifacts/tts/hindi"),
    (
        str(PROJECT_ROOT / "third_party" / "indic_tiny_tts" / "LICENSE.md"),
        "third_party/indic_tiny_tts",
    ),
    (
        str(PROJECT_ROOT / "third_party" / "indic_tiny_tts" / "README.md"),
        "third_party/indic_tiny_tts",
    ),
]
datas += collect_data_files("mediapipe")
datas += [
    (
        str(PROJECT_ROOT / "indic_tiny_tts" / "textnorm" / "_data"),
        "indic_tiny_tts/textnorm/_data",
    ),
    (
        str(PROJECT_ROOT / "indic_tiny_tts" / "textnorm" / "_translit"),
        "indic_tiny_tts/textnorm/_translit",
    ),
    (
        str(PROJECT_ROOT / "indic_tiny_tts" / "textnorm" / "LICENSE-indic_numtowords"),
        "indic_tiny_tts/textnorm",
    ),
    (
        str(PROJECT_ROOT / "indic_tiny_tts" / "vendor" / "matcha" / "LICENSE"),
        "indic_tiny_tts/vendor/matcha",
    ),
    (
        str(PROJECT_ROOT / "indic_tiny_tts" / "vendor" / "matcha" / "UPSTREAM.txt"),
        "indic_tiny_tts/vendor/matcha",
    ),
    (
        str(PROJECT_ROOT / "indic_tiny_tts" / "vendor" / "vocos" / "LICENSE"),
        "indic_tiny_tts/vendor/vocos",
    ),
    (
        str(PROJECT_ROOT / "indic_tiny_tts" / "vendor" / "vocos" / "UPSTREAM.txt"),
        "indic_tiny_tts/vendor/vocos",
    ),
]

binaries = []
binaries += collect_dynamic_libs("mediapipe")
binaries += collect_dynamic_libs("onnxruntime")

hiddenimports = [
    *collect_submodules("pyttsx3.drivers"),
    "win32com.client",
    "win32com.server.util",
    "pythoncom",
    "pywintypes",
    "PyQt6.QtSvg",
    "indic_tiny_tts.textnorm.en",
]

# Exclude PyTorch & training/research/test dependencies (keep matplotlib: MediaPipe drawing_utils imports pyplot)
excludes = [
    "torch",
    "torchvision",
    "torchaudio",
    "timm",
    "onnx",
    "onnxscript",
    "onnx_ir",
    "sklearn",
    "scikit-learn",
    "scipy",
    "seaborn",
    "pandas",
    "kaggle",
    "kagglesdk",
    "datasets",
    "huggingface_hub",
    "pyarrow",
    "sympy",
    "pytest",
    "flake8",
    "tkinter",
    "_tkinter",
    "IPython",
    "jupyter_core",
    "nbformat",
    "jupytext",
]

a = Analysis(
    [str(PROJECT_ROOT / "main.py")],
    pathex=[str(PROJECT_ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

# Guard against transitive leakage of excluded training/legacy artifacts into bundle
_EXCLUDED_TOP = {
    "torch",
    "torchvision",
    "torchaudio",
    "timm",
    "onnx",
    "onnxscript",
    "onnx_ir",
    "sklearn",
    "scipy",
    "seaborn",
    "pandas",
    "kaggle",
    "kagglesdk",
    "datasets",
    "huggingface_hub",
    "pyarrow",
    "sympy",
    "pytest",
    "flake8",
    "tkinter",
}


def _keep_toc_entry(entry):
    name = entry[0].replace("\\", "/")
    top = name.split("/")[0].split(".")[0]
    if top in _EXCLUDED_TOP:
        return False
    if name.endswith(".pt") or name.endswith(".onnx.data"):
        return False
    if Path(name).name in {"silentspeak.onnx", "bilstm.onnx", "cnn_bigru.onnx", "tcn_1d.onnx"}:
        return False
    return True


a.pure = [e for e in a.pure if _keep_toc_entry(e)]
a.binaries = [e for e in a.binaries if _keep_toc_entry(e)]
a.datas = [e for e in a.datas if _keep_toc_entry(e)]

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=APP_NAME,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=DEBUG_BUILD,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(ICON_PATH) if ICON_PATH.is_file() else None,
    version=str(VERSION_INFO_PATH) if VERSION_INFO_PATH.is_file() else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name=APP_NAME,
)
