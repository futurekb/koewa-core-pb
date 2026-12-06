"""koewa-suite（faster-whisper）で manifest の音声を文字起こしして、examples/transcribe.rs と同じ形の JSONL に書く。
candle 版と同じ条件にする: 語彙（hotwords）なし、Silero VAD なし。1 回目と 2 回目の設定は koewa-suite の既定のまま。
使い方: python -I tools/eval_stt_ref.py <koewa-suite> <manifest.jsonl> <出力.jsonl> [--model large-v3-turbo] [--compute float16] [--first-only] [--limit N]
"""
import argparse
import json
import sys
import time
from dataclasses import replace
from math import gcd
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("suite")
    ap.add_argument("manifest")
    ap.add_argument("out")
    ap.add_argument("--model", default="large-v3-turbo")
    ap.add_argument("--compute", default="float16")
    ap.add_argument("--first-only", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    sys.path.insert(0, a.suite)
    import numpy as np
    import soundfile as sf
    from faster_whisper import WhisperModel
    from scipy import signal

    import irodori_tts.stt as stt

    sr_target = 16000
    model = WhisperModel(a.model, device="cuda", compute_type=a.compute)
    cfg = replace(stt.TranscribeConfig(), hotwords="", verify_vad=False, retry_enabled=not a.first_only)
    manifest = Path(a.manifest)
    rows = [json.loads(l) for l in manifest.read_text(encoding="utf-8").splitlines() if l.strip()][: a.limit]
    with open(a.out, "w", encoding="utf-8") as f:
        for i, row in enumerate(rows):
            path = manifest.parent / row["audio"]
            audio, sr = sf.read(str(path), dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            if sr != sr_target:
                g = gcd(sr, sr_target)
                audio = signal.resample_poly(audio, sr_target // g, sr // g).astype(np.float32)
            t = time.perf_counter()
            r = stt.transcribe(model, audio, sr_target, config=cfg)
            el = time.perf_counter() - t
            out = {
                "audio": path.name,
                "reference": row.get("text", ""),
                "hypothesis": r.text,
                "confidence": r.confidence,
                "avg_logprob": r.avg_logprob,
                "no_speech_prob": r.no_speech_prob,
                "compression_ratio": r.compression_ratio,
                "passes": r.passes,
                "rejected": r.rejected,
                "duration": len(audio) / sr_target,
                "elapsed": el,
            }
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
            print(f"{i + 1}/{len(rows)} {path.name} {el * 1000:.0f} ms {r.confidence:.2f}: {r.text}")


if __name__ == "__main__":
    main()
