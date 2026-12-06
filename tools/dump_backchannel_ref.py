"""koewa-suite の相づちの判定（BackchannelPolicy）と、クリップの形を整える処理（time_stretch・trim_edge_silence）の出力を書き出す。
candle 版の src/turn/backchannel.rs と src/audio/stretch.rs が同じ結果になるかを確かめるため（examples/check_backchannel.rs で比べる）。
使い方: python -I tools/dump_backchannel_ref.py <koewa-suite> <出力.json> [--turns talk_turns.jsonl]
- 判定: 決まった文と、talk_turns.jsonl の相手の発言（あれば）を、句読点ごとに伸ばしながら「間」に入ったことにして判定する。
  推定器・声の高さ・音・意味は渡さない（koewa-core は規則の言い終わりの判定だけを使う）。
- 形: 決まった作り方の音（無音・音・雑音）を、いくつかの倍率で縮め、前後の無音を削る。
talk_turns.jsonl を使うと書き出すものに会話の中身が入るので、リポジトリの外に置くこと。
"""
import argparse
import json
import re
import sys
from pathlib import Path

# 決まった文（どの規則も通るように）
TEXTS = [
    "今日は駅前のパン屋に行って、そしたら閉まってて、実は昨日もで、",
    "赤じゃなくて、青のほうがいいかなって思ってて、",
    "火曜、いや水曜に、会議があって、それで",
    "それは、なんていうか、えーっと",
    "あれってすごいよねー、ほんとに、と思うんだけど",
    "明日の天気はどうなのか",
    "お菓子とか、ジュースとか、",
    "それで…、まあ、",
    "いや、それは違うと思うけど、",
    "ねえ、",
    "この前まさかの雨で、びっくりして、傘も無くて、",
    "それでいいと思います。",
    "ちゃうちゃう、そっちやなくて、",
]
# 判定する間の長さ（秒）と、間の間隔（秒）。4 秒より短い間隔も混ぜる
SILENCES = [0.7, 0.66, 1.0, 0.9]
STEP_SEC = [2.5, 4.5, 3.0, 5.0]
# 言い終わりごとの確定のしきい値（koewa-core の TurnConfig の既定）
THRESHOLD = {"complete": 0.35, "neutral": 0.6, "incomplete": 1.4, "unknown": 0.6}
# 1 文字あたりの声の秒数（声の長さの代わり）
VOICED_PER_CHAR = 0.12


def prefixes(text: str) -> list[str]:
    """句読点・空白の後ろで切った、伸びていく途中の文（最後は全文）"""
    cuts = [m.end() for m in re.finditer(r"[、。,，\s…]+", text)]
    out = [text[:c] for c in cuts if c < len(text)] + [text]
    return [p for i, p in enumerate(out) if p and p not in out[:i]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("suite")
    ap.add_argument("out_json")
    ap.add_argument("--turns")
    a = ap.parse_args()
    sys.path.insert(0, a.suite)
    import numpy as np

    from voice_suite.audio.time_stretch import time_stretch
    from voice_suite.engine.voice_engine import trim_edge_silence
    from voice_suite.stt.backchannel_policy import BackchannelConfig, BackchannelInput, BackchannelPolicy
    from voice_suite.stt.endpointing import RuleBasedEndpointer
    from voice_suite.stt.turn_features import speech_chars

    texts = list(TEXTS)
    if a.turns:
        rows = [json.loads(l) for l in Path(a.turns).read_text(encoding="utf-8").splitlines() if l.strip()]
        texts += [t for t in dict.fromkeys(r.get("text") or "" for r in rows) if t]

    ep = RuleBasedEndpointer()
    policy = BackchannelPolicy(BackchannelConfig(mode="on"))
    steps = []
    now = 10.0
    k = 0
    for turn_id, text in enumerate(texts, start=1):
        for p in prefixes(text):
            silence = SILENCES[k % len(SILENCES)]
            now += STEP_SEC[k % len(STEP_SEC)]
            k += 1
            comp = ep.judge(p)
            inp = BackchannelInput(
                now=now, turn_id=turn_id, holding=True, silence=silence, threshold=THRESHOLD[comp.value],
                pause_started=now - silence, segment_open=False, transcript_fresh=True, text=p,
                completeness=comp, voiced_sec=round(VOICED_PER_CHAR * speech_chars(p), 3))
            d = policy.decide(inp)
            # 同じ間をもう一度聞いても判定しない
            again = policy.decide(inp)
            steps.append({
                "now": now, "turn_id": turn_id, "silence": silence, "threshold": THRESHOLD[comp.value],
                "pause_started": inp.pause_started, "text": p, "completeness": comp.value, "voiced_sec": inp.voiced_sec,
                "want": None if d is None else {"kind": d.kind.value, "reason": d.reason},
                "again": again is not None,
            })

    sr = 48000
    rng = np.random.default_rng(7)
    t = np.arange(int(0.45 * sr)) / sr
    voice = (0.4 * np.sin(2 * np.pi * (180 + 120 * t) * t) * np.hanning(len(t))).astype(np.float32)
    signal = np.concatenate([np.zeros(int(0.12 * sr)), voice + 0.01 * rng.standard_normal(len(t)), np.zeros(int(0.2 * sr))]).astype(np.float32)
    stretch = [{"rate": r, "want": time_stretch(signal, r, sr).tolist()} for r in (1.4 / 1.3, 1.25, 0.9)]
    out = {
        "steps": steps,
        "speech_chars": [{"text": x, "want": speech_chars(x)} for x in texts],
        "signal": signal.tolist(),
        "sample_rate": sr,
        "stretch": stretch,
        "trim": trim_edge_silence(signal, sr).tolist(),
    }
    Path(a.out_json).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    react = sum(1 for s in steps if s["want"] and s["want"]["kind"] != "none")
    print(f"{len(steps)} 回の間（相づち {react} 回）・縮める {len(stretch)} 通り")


if __name__ == "__main__":
    main()
