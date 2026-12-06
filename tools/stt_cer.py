"""文字起こしの JSONL（examples/transcribe.rs・tools/eval_stt_ref.py の出力）の文字誤り率を並べる。
逐語の CER と、句読点・空白を除いた CER（koewa-suite の eval_stt_models.py と同じ除き方）を出す。
2 つ以上渡すと、1 つ目と結果が違う行を --diffs 件まで並べる。
使い方: python -I tools/stt_cer.py <a.jsonl> [<b.jsonl> ...] [--diffs N]
"""
import argparse
import json
import statistics
import unicodedata

import jiwer

# 句読点（P*）と空白（Z*）、飾りの記号。長音「ー」は Lm なので残る
STRIP_CATEGORIES = ("P", "Z")
STRIP_SYMBOLS = frozenset("～〜♪")


def strip_punct(text: str) -> str:
    return "".join(
        ch for ch in text
        if not unicodedata.category(ch).startswith(STRIP_CATEGORIES) and ch not in STRIP_SYMBOLS and not ch.isspace()
    )


def cer(refs: list[str], hyps: list[str]) -> float:
    pairs = [(r, h) for r, h in zip(refs, hyps) if r]
    return float(jiwer.cer([r for r, _ in pairs], [h for _, h in pairs])) if pairs else float("nan")


def load(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--diffs", type=int, default=20)
    a = ap.parse_args()
    runs = {p: {r["audio"]: r for r in load(p)} for p in a.files}
    common = sorted(set.intersection(*(set(r) for r in runs.values())))
    print(f"共通の音声 {len(common)} 件")
    print(f"{'file':<48} {'CER':>7} {'句読点なし':>9} {'信頼度中央':>9} {'2回目':>5} {'時間中央ms':>9} {'RTF':>6}")
    for p, rows in runs.items():
        rs = [rows[k] for k in common]
        refs = [r["reference"] for r in rs]
        hyps = [r["hypothesis"] for r in rs]
        conf = statistics.median(r["confidence"] for r in rs)
        retry = sum(1 for r in rs if r.get("passes", 1) > 1)
        el = [r["elapsed"] for r in rs[1:]] or [r["elapsed"] for r in rs]
        rtf = sum(el) / max(1e-9, sum(r["duration"] for r in (rs[1:] or rs)))
        print(f"{p[-48:]:<48} {cer(refs, hyps):>7.4f} {cer([strip_punct(x) for x in refs], [strip_punct(x) for x in hyps]):>9.4f} "
              f"{conf:>9.3f} {retry:>5} {statistics.median(el) * 1000:>9.0f} {rtf:>6.3f}")
    if len(a.files) >= 2:
        base, *others = a.files
        n = 0
        for k in common:
            hs = [runs[p][k]["hypothesis"] for p in a.files]
            if len(set(hs)) > 1 and n < a.diffs:
                n += 1
                print(f"\n{k}  正解: {runs[base][k]['reference']}")
                for p, h in zip(a.files, hs):
                    print(f"  {p[-30:]:<30} {h}")
        same = sum(1 for k in common if len({runs[p][k]['hypothesis'] for p in a.files}) == 1)
        print(f"\n完全に同じ文: {same} / {len(common)}")


if __name__ == "__main__":
    main()
