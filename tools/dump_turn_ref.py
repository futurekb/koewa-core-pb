"""koewa-suite のターンの部品（言い終わりの判定・返答の分け方・区切り器）の出力を書き出す。
candle 版の src/turn/ が同じ結果になるかを確かめるため（examples/check_turn.rs で比べる）。
使い方: python -I tools/dump_turn_ref.py <koewa-suite> <talk_turns.jsonl> <wav のフォルダ> <出力.json> <出力.wav> [--wavs N]
- talk_turns.jsonl の text（相手の発言）で言い終わりを判定し、reply（AI の返答）を分ける
- wav のフォルダの先頭 N 本を、無音を挟んでつないだ音声を区切り器に通す（つないだ音声は 出力.wav に書く）
書き出すものには会話の中身が入るので、リポジトリの外に置くこと。
"""
import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("suite")
    ap.add_argument("turns")
    ap.add_argument("wav_dir")
    ap.add_argument("out_json")
    ap.add_argument("out_wav")
    ap.add_argument("--wavs", type=int, default=20)
    a = ap.parse_args()
    sys.path.insert(0, a.suite)
    import numpy as np
    import soundfile as sf

    from irodori_tts.speech_segmenter import SegmenterConfig, SpeechSegmenter
    from irodori_tts.text_chunking import plan_known_text_chunks
    from voice_suite.stt.endpointing import RuleBasedEndpointer

    rows = [json.loads(l) for l in Path(a.turns).read_text(encoding="utf-8").splitlines() if l.strip()]
    texts = sorted({r.get("text") or "" for r in rows} | {"", "それって、", "えっとー..", "何時？", "あー、確かに"})
    replies = sorted({r.get("reply") or "" for r in rows if r.get("reply")})
    ep = RuleBasedEndpointer()
    out = {
        "endpoint": [{"text": t, "want": ep.judge(t).value} for t in texts],
        "chunks": [{"text": t, "want": plan_known_text_chunks(t, 80, first=True)} for t in replies],
    }

    sr = 16000
    gap = np.zeros(int(1.2 * sr), dtype=np.float32)
    parts = [np.zeros(int(1.0 * sr), dtype=np.float32)]
    for p in sorted(Path(a.wav_dir).glob("*.wav"))[: a.wavs]:
        x, r = sf.read(str(p), dtype="float32")
        if r != sr:
            continue
        parts += [x if x.ndim == 1 else x.mean(axis=1), gap]
    audio = np.concatenate(parts)
    sf.write(a.out_wav, audio, sr, subtype="FLOAT")
    seg = SpeechSegmenter(SegmenterConfig())
    block = SegmenterConfig().block_samples()
    found, levels = [], []
    for i in range(0, len(audio) - block + 1, block):
        for s in seg.push(audio[i:i + block]):
            found.append({"block": i // block, "samples": int(s.audio.size), "speech_sec": s.speech_sec,
                          "peak_db": s.peak_db, "floor_db": s.noise_floor_db, "reason": s.reason})
        levels.append(seg.level_db)
    out["segments"] = found
    out["levels"] = levels
    with open(a.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print({k: len(v) for k, v in out.items()})


if __name__ == "__main__":
    main()
