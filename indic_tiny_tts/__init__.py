"""indic-tiny-tts: small single-language text-to-speech models. See README.md.

TinyTTS (PyTorch, CPU/CUDA/MPS) and TinyTTSOnnx (numpy + onnxruntime, no torch) are imported lazily, so either
works without the other runtime's dependencies installed.
"""
__all__ = ["TinyTTS", "TinyTTSOnnx", "pick_device"]
__version__ = "0.4.3"


def __getattr__(name):
    if name in ("TinyTTS", "pick_device"):
        from . import infer

        return getattr(infer, name)
    if name == "TinyTTSOnnx":
        from .export.onnx_infer import TinyTTSOnnx

        return TinyTTSOnnx
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
