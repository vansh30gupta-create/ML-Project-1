"""Torch-free ONNX runtime for released indic-tiny-tts models (same API as the PyTorch `TinyTTS`).

    from indic_tiny_tts import TinyTTSOnnx     # = indic_tiny_tts.export.onnx_infer; in this repo: tts.export.onnx_infer
    tts = TinyTTSOnnx.from_pretrained("sulabhkatiyar/indic-tiny-tts-tamil", threads=4)  # repo id or local folder
    wav = tts.synthesize("வணக்கம்", voice="female")      # float32 numpy array, tts.sample_rate Hz
    tts.save_wav(wav, "hello.wav")

Dependencies: numpy, onnxruntime (+ huggingface_hub to download by repo id); text via the stdlib-only `textnorm`.
Reads config.json + onnx/{text_encoder,flow_decoder,vocoder}.onnx (written by `python -m tts.export.onnx`).
Same text frontend, durations, length regulation, Euler solver and ISTFT as the PyTorch runtime; with identical
noise both give the same audio up to float32 rounding (tests/tts/test_export.py). The noise itself comes from
numpy, so a given `seed` does NOT reproduce the PyTorch runtime's audio for that seed (pass `noise=` for that).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np
import onnxruntime as ort

from indic_tiny_tts.frontend.textproc import MIN_FRAMES, TextFrontendMixin, check_speed
from indic_tiny_tts.frontend.tokenizer import Tokenizer

CONFIG = "config.json"
ONNX_DIR = "onnx"
GRAPHS = ("text_encoder", "flow_decoder", "vocoder")
DEFAULT_REPO = "sulabhkatiyar/indic-tiny-tts-hindi"  # rewritten by tts.release.build_hf


def _resolve(path_or_repo: str, revision: str | None = None) -> Path:
    p = Path(path_or_repo).expanduser()
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(path_or_repo, revision=revision, allow_patterns=[CONFIG, f"{ONNX_DIR}/*"]))


def torch_linspace(start: float, end: float, steps: int) -> np.ndarray:
    """float32 torch.linspace (symmetric two-sided formula, so the values match torch bit for bit)."""
    if steps == 1:
        return np.array([start], dtype=np.float32)
    step = np.float32((end - start) / (steps - 1))
    i = np.arange(steps)
    half = steps // 2
    out = np.where(i < half, np.float32(start) + step * i.astype(np.float32),
                   np.float32(end) - step * (steps - 1 - i).astype(np.float32))
    return out.astype(np.float32)


def durations(logw: np.ndarray, length_scale: float, frame_multiple: int):
    """logw[Tx] (float32) -> (w_ceil[Tx] float32, y_length, padded frame count), exactly as
    MultiCondMatcha.synthesise: w_ceil = ceil(exp(logw)) * length_scale, y_length = max(sum, 1) truncated."""
    w_ceil = np.ceil(np.exp(logw.astype(np.float32))).astype(np.float32) * np.float32(length_scale)
    y_len = int(max(np.float32(np.sum(w_ceil, dtype=np.float64)), np.float32(1.0)))
    y_pad = -(-y_len // frame_multiple) * frame_multiple
    return w_ceil, y_len, y_pad


def length_regulate(mu_x: np.ndarray, w_ceil: np.ndarray, y_len: int, y_pad: int):
    """mu_x[C,Tx] -> (mu_y[C,y_pad], y_mask[y_pad]): frame j copies token i iff cum[i-1] <= j < cum[i]
    (glow-tts generate_path; the cumulative sum is accumulated in float64 like torch's CPU cumsum)."""
    cum = np.cumsum(w_ceil.astype(np.float64)).astype(np.float32)
    j = np.arange(y_pad, dtype=np.float32)
    tok = np.searchsorted(cum, j, side="right")  # first i with cum[i] > j
    valid = (tok < len(cum)) & (j < np.float32(y_len))
    mu_y = np.where(valid[None, :], mu_x[:, np.minimum(tok, len(cum) - 1)], np.float32(0.0)).astype(np.float32)
    return mu_y, valid.astype(np.float32)


def istft(real: np.ndarray, imag: np.ndarray, n_fft: int, hop: int, padding: str = "center") -> np.ndarray:
    """[F,T] spectrum -> waveform, equal to torch.istft(center=True, hann window) (Vocos 'center' padding), or the
    Vocos 'same'-padding ISTFT. Computed in float64, returned as float32."""
    spec = real.astype(np.float64) + 1j * imag.astype(np.float64)
    t = spec.shape[1]
    window = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_fft) / n_fft)  # periodic hann (torch.hann_window)
    frames = np.fft.irfft(spec, n=n_fft, axis=0).T * window  # [T, n_fft]
    total = n_fft + hop * (t - 1)
    y = np.zeros(total)
    env = np.zeros(total)
    if n_fft % hop == 0:  # vectorised overlap-add
        r = n_fft // hop
        yb, eb = y.reshape(-1, hop), env.reshape(-1, hop)
        f = frames.reshape(t, r, hop)
        w2 = (window * window).reshape(r, hop)
        for k in range(r):
            yb[k:k + t] += f[:, k]
            eb[k:k + t] += w2[k]
    else:
        for i in range(t):
            y[i * hop:i * hop + n_fft] += frames[i]
            env[i * hop:i * hop + n_fft] += window * window
    pad = n_fft // 2 if padding == "center" else (n_fft - hop) // 2
    if padding not in ("center", "same"):
        raise ValueError(padding)
    y, env = y[pad:total - pad], env[pad:total - pad]
    if (env < 1e-11).any():
        raise RuntimeError("istft: window overlap-add is ~0 (NOLA violated)")
    return (y / env).astype(np.float32)


class TinyTTSOnnx(TextFrontendMixin):  # normalize / _chunks / _ids / save_wav / tts_to_file
    def __init__(self, folder: str | Path, threads: int | None = None, providers: list | None = None):
        folder = Path(folder)
        self.config = cfg = json.loads((folder / CONFIG).read_text(encoding="utf-8"))
        self.manifest = json.loads((folder / ONNX_DIR / "onnx_manifest.json").read_text())
        self.lang = cfg["language"]
        self.sample_rate = int(cfg["sample_rate"])
        self.voices = dict(cfg["voices"])
        self.default_voice = cfg.get("default_voice", next(iter(self.voices)))
        self.tokenizer = Tokenizer.from_dict(cfg["vocab"])  # strict: refuses a different text normaliser version
        syn = cfg.get("synthesis", {})
        self.n_timesteps = int(syn.get("n_timesteps", 4))
        self.temperature = float(syn.get("temperature", 0.667))
        self.length_scale = dict(syn.get("length_scale", {}))
        self.style = syn.get("style", "read")
        self.pause_s = float(syn.get("sentence_pause_s", 0.15))
        self.mel_mean, self.mel_std = (np.float32(x) for x in cfg["mel_stats"])
        head = cfg["vocoder"]["head"]
        self.n_fft, self.hop, self.padding = int(head["n_fft"]), int(head["hop_length"]), head.get("padding", "same")
        self.frame_multiple = int(self.manifest["frame_multiple"])
        self.max_tokens = int(self.manifest["max_tokens"])
        ids = cfg.get("ids")
        if ids is None:  # folders built before the ids table existed
            from indic_tiny_tts.constants import LANG_ID, SPK_ID, STYLE_ID

            ids = {"language": LANG_ID[self.lang], "speakers": {s: SPK_ID[s] for s in self.voices.values()},
                   "styles": {self.style: STYLE_ID[self.style]}}
        self.ids = ids
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.inter_op_num_threads = 1
        if threads:
            so.intra_op_num_threads = int(threads)
        self.threads = threads
        prov = providers or ["CPUExecutionProvider"]
        self.sessions = {g: ort.InferenceSession(str(folder / ONNX_DIR / f"{g}.onnx"), sess_options=so,
                                                 providers=prov) for g in GRAPHS}

    @classmethod
    def from_pretrained(cls, path_or_repo: str, revision: str | None = None, threads: int | None = None,
                        providers: list | None = None) -> "TinyTTSOnnx":
        return cls(_resolve(path_or_repo, revision), threads=threads, providers=providers)

    # ------------------------------------------------------------------ stages (exposed for parity tests)
    def encode(self, ids: list[int], spk: str) -> dict:
        if len(ids) > self.max_tokens:
            raise ValueError(f"{len(ids)} tokens > {self.max_tokens} (the text frontend chunks long text)")
        i64 = np.int64
        mu_x, logw, cond = self.sessions["text_encoder"].run(None, {
            "tokens": np.asarray([ids], dtype=i64), "token_lengths": np.asarray([len(ids)], dtype=i64),
            "language": np.asarray([self.ids["language"]], dtype=i64),
            "speaker": np.asarray([self.ids["speakers"][spk]], dtype=i64),
            "style": np.asarray([self.ids["styles"][self.style]], dtype=i64)})
        return {"mu_x": mu_x, "logw": logw, "cond": cond}

    def decode(self, mu_y: np.ndarray, y_mask: np.ndarray, cond: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Euler ODE from x0 = z (already temperature-scaled noise [1,C,Ty]) -> normalised mel [1,C,Ty]."""
        sess = self.sessions["flow_decoder"]
        mask = y_mask.reshape(1, 1, -1).astype(np.float32)
        mu = mu_y.reshape(1, *mu_y.shape[-2:]).astype(np.float32)
        t_span = torch_linspace(0.0, 1.0, self.n_timesteps + 1)
        x, t, dt = z.astype(np.float32), t_span[0], t_span[1] - t_span[0]
        for step in range(1, len(t_span)):
            v = sess.run(None, {"x": x, "mask": mask, "mu": mu, "t": np.asarray([t], np.float32), "cond": cond})[0]
            x = x + dt * v
            t = t + dt
            if step < len(t_span) - 1:
                dt = t_span[step + 1] - t
        return x

    def vocode(self, mel: np.ndarray) -> np.ndarray:
        real, imag = self.sessions["vocoder"].run(None, {"mel": mel.astype(np.float32)})
        return istft(real[0], imag[0], self.n_fft, self.hop, self.padding)

    def acoustic(self, ids: list[int], spk: str, length_scale: float,
                 noise: Callable[[tuple], np.ndarray]) -> dict:
        enc = self.encode(ids, spk)
        w_ceil, y_len, y_pad = durations(enc["logw"][0, 0], length_scale, self.frame_multiple)
        mu_y, y_mask = length_regulate(enc["mu_x"][0], w_ceil, y_len, y_pad)
        z = np.asarray(noise((1, mu_y.shape[0], y_pad)), dtype=np.float32) * np.float32(self.temperature)
        dec = self.decode(mu_y, y_mask, enc["cond"], z)[:, :, :y_len]
        mel = dec * self.mel_std + self.mel_mean
        return {**enc, "w_ceil": w_ceil, "durations": np.round(w_ceil).astype(np.int64), "mel_length": y_len,
                "mu_y": mu_y, "z": z, "mel": mel.astype(np.float32)}

    # ------------------------------------------------------------------ audio
    def synthesize(self, text: str, voice: str | None = None, speed: float = 1.0, seed: int | None = None,
                   noise: Callable[[tuple], np.ndarray] | None = None) -> np.ndarray:
        """Text -> mono float32 waveform in [-1, 1] at `self.sample_rate`. speed > 1 talks faster.
        noise: optional callable shape -> N(0,1) float32 array (default: numpy Generator seeded with `seed`)."""
        voice = voice or self.default_voice
        if voice not in self.voices:
            raise ValueError(f"unknown voice {voice!r}; choose from {sorted(self.voices)}")
        spk = self.voices[voice]
        length_scale = float(self.length_scale.get(spk, 1.0)) / check_speed(speed)
        if noise is None:
            rng = np.random.default_rng(seed)
            noise = lambda shape: rng.standard_normal(shape, dtype=np.float32)  # noqa: E731
        pause = np.zeros(int(self.pause_s * self.sample_rate), dtype=np.float32)
        pieces = []
        for chunk in self._chunks(self.normalize(text)):
            out = self.acoustic(self._ids(chunk), spk, length_scale, noise)
            if out["mel_length"] < MIN_FRAMES:  # same rule as the PyTorch runtime
                continue
            mel = out["mel"]
            wav = np.clip(self.vocode(mel), -1.0, 1.0).astype(np.float32)
            if pieces:
                pieces.append(pause)
            pieces.append(wav)
        return np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)


def _main(argv=None) -> int:
    import argparse
    import time

    ap = argparse.ArgumentParser(description="Synthesize speech with a released indic-tiny-tts model (ONNX).")
    ap.add_argument("text")
    ap.add_argument("--model", default=DEFAULT_REPO, help="HF repo id or local folder (with onnx/)")
    ap.add_argument("--voice", default=None)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("-o", "--out", default="out.wav")
    a = ap.parse_args(argv)
    tts = TinyTTSOnnx.from_pretrained(a.model, threads=a.threads)
    t0 = time.perf_counter()
    wav = tts.synthesize(a.text, voice=a.voice, speed=a.speed, seed=a.seed)
    dt = time.perf_counter() - t0
    tts.save_wav(wav, a.out)
    dur = len(wav) / tts.sample_rate
    print(f"wrote {a.out}: {dur:.2f} s audio in {dt:.2f} s (real-time factor {dt / max(dur, 1e-9):.3f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
