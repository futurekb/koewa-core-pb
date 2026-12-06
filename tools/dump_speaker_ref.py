"""Reference features and embedding for the speaker model (issue #120), to check the Rust port.

Writes, for one WAV, the mean-normalized Kaldi fbank (kaldi-native-fbank) and the L2-normalized
WeSpeaker ResNet34 embedding (onnxruntime), the same way spikes/speaker/eval.py computed them.

Usage:
    uv run --no-project --with onnxruntime --with kaldi-native-fbank --with numpy --with soundfile \
        --with scipy --with safetensors python -I tools/dump_speaker_ref.py <model.onnx> <in.wav> <out.safetensors>
Then:
    cargo run --release --example check_speaker -- <model.onnx> <out.safetensors>
"""

from __future__ import annotations

import sys
from pathlib import Path

import kaldi_native_fbank as knf
import numpy as np
import onnxruntime as ort
import soundfile as sf
from safetensors.numpy import save_file
from scipy.signal import resample_poly

SAMPLE_RATE = 16_000
NUM_MEL_BINS = 80
PCM_SCALE = 32768.0


def load(path: Path) -> np.ndarray:
    """Read a WAV as mono float32 at 16 kHz."""
    x, rate = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if rate != SAMPLE_RATE:
        g = np.gcd(rate, SAMPLE_RATE)
        x = resample_poly(x, SAMPLE_RATE // g, rate // g).astype(np.float32)
    return x


def fbank(x: np.ndarray) -> np.ndarray:
    opts = knf.FbankOptions()
    opts.frame_opts.dither = 0.0
    opts.frame_opts.samp_freq = SAMPLE_RATE
    opts.mel_opts.num_bins = NUM_MEL_BINS
    fb = knf.OnlineFbank(opts)
    fb.accept_waveform(SAMPLE_RATE, (x * PCM_SCALE).tolist())
    fb.input_finished()
    feats = np.stack([fb.get_frame(i) for i in range(fb.num_frames_ready)])
    return (feats - feats.mean(axis=0, keepdims=True)).astype(np.float32)


def main() -> None:
    model, wav, out = (Path(a) for a in sys.argv[1:4])
    x = load(wav)
    feats = fbank(x)
    session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    e = session.run(None, {session.get_inputs()[0].name: feats[None]})[0][0]
    e = (e / (np.linalg.norm(e) + 1e-12)).astype(np.float32)
    save_file({"audio": x.astype(np.float32), "fbank": feats, "embedding": e}, str(out))
    print(f"{wav.name}: {len(x) / SAMPLE_RATE:.2f} s, {feats.shape[0]} frames -> {out}")


if __name__ == "__main__":
    main()
