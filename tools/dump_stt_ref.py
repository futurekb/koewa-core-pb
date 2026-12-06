"""koewa-suite（faster-whisper）で、文字起こしの前処理とメルの値を書き出す。
candle 版の前処理（stt/preprocess.rs）とメル（stt/mel.rs）が同じ値になるかを確かめるため（examples/check_stt_ref.rs で比べる）。
使い方: python -I tools/dump_stt_ref.py <koewa-suite> <16 kHz の wav> <出力.safetensors>
書き出すもの:
  audio     読んだ波形（16 kHz・モノラル）
  prepared  stt.prepare_audio を通した波形（高域通過・音量・1 秒への埋め）
  mel       FeatureExtractor(128) の出力（128 × フレーム数。faster-whisper は最後の 1 フレームを使わない）
  filters   メルのフィルタ（128 × 201）
  sos       80 Hz の高域通過（2 次の Butterworth、1 × 6）
"""
import sys

sys.path.insert(0, sys.argv[1])
import numpy as np
import soundfile as sf
from faster_whisper.feature_extractor import FeatureExtractor
from safetensors.numpy import save_file
from scipy import signal

import irodori_tts.stt as stt

SAMPLE_RATE = 16000
N_MELS = 128


def main() -> None:
    _, wav, out = sys.argv[1:4]
    audio, sr = sf.read(wav, dtype="float32")
    if sr != SAMPLE_RATE:
        raise SystemExit(f"{wav}: {sr} Hz（16 kHz だけ）")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    cfg = stt.TranscribeConfig()
    prepared = stt.prepare_audio(audio, SAMPLE_RATE, cfg)
    fe = FeatureExtractor(feature_size=N_MELS)
    mel = fe(prepared)
    sos = signal.butter(2, cfg.highpass_hz, btype="high", fs=SAMPLE_RATE, output="sos")
    save_file(
        {
            "audio": np.ascontiguousarray(audio, dtype=np.float32),
            "prepared": np.ascontiguousarray(prepared, dtype=np.float32),
            "mel": np.ascontiguousarray(mel, dtype=np.float32),
            "filters": np.ascontiguousarray(fe.mel_filters, dtype=np.float32),
            "sos": np.ascontiguousarray(sos, dtype=np.float64),
        },
        out,
    )
    print(f"{wav}: {len(audio)} samples → mel {mel.shape}")


if __name__ == "__main__":
    main()
