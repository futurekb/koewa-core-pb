"""koewa-suite の記憶の整理（Companion._glean_batch）を、決めておいた記録係の答えで動かし、依頼と結果を書き出す。
koewa-core の src/llm/memory.rs と examples/check_memory.rs で比べる。
使い方: python -I tools/dump_memory_ref.py <koewa-suite> <出力.json>

LLM は呼ばない（記録係の答えは下の CASES に書いた JSON）。koewa-suite のファイルは読み書きしない（一時フォルダに作る）。
"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, sys.argv[1])
from voice_suite.remote.companion import Companion  # noqa: E402
from voice_suite.remote.user_profile import UserProfile  # noqa: E402

# 2026-11-28 23:45 と 2026-11-29 0:10（日本時間）
AT1, AT2 = 1795877100.0, 1795878600.0

BASE = {
    "user_name": "", "user_call": "", "ai_name": "ひより",
    "user_facts": ["ユーザーは東京に住んでいる"],
    "facts": ["11/1（土）: ユーザーは猫を飼っている", "ユーザーは辛いものが好き"],
    "summary": "猫の話をした。",
}
TURNS = [
    {"user": "俺、健太っていうんだ。最近はラーメンに飽きて、カレーばっかり", "reply": "へえ、私はテレビで激辛特集を見てたよ", "at": AT1},
    {"user": "けんって呼んで。土曜は空いてる", "reply": "けんね！土曜、楽しみ", "at": AT2},
]

CASES = [
    {"name": "names_facts_outdated_summary", "state": BASE, "turns": TURNS, "result": {
        "user_name": "健太", "user_call": "けん", "ai_name": None,
        "new_user_facts": ["ユーザーはカレーが好き"],
        "new_facts": ["ユーザーは最近ラーメンに飽きた", "ユーザーは激辛特集を見た", "ユーザーのパスワードは1234", "ユーザーは土曜が空いている"],
        "outdated": [3, 99, "x"],
        "summary_addition": "健太がカレーの話をした。激辛特集の話もした。"}},
    {"name": "empty_record", "state": {"user_name": "", "user_call": "", "ai_name": "", "user_facts": [], "facts": [], "summary": ""},
     "turns": TURNS[:1], "result": {"ai_name": "健太", "new_facts": ["10/3（金）: ユーザーはカレーばかり食べている"], "summary_addition": "カレーの話。"}},
    {"name": "many_facts", "state": {**BASE, "facts": [f"11/{d % 28 + 1}（土）: ユーザーは趣味{d}をしている" for d in range(38)] + ["ユーザーはラーメンが好き", "ユーザーはカレーを作った"]},
     "turns": TURNS, "result": {"new_facts": ["ユーザーはラーメンに飽きた", "ユーザーは趣味3をしている"], "outdated": [1, 2, 31]}},
    {"name": "summary_overflow", "state": {**BASE, "summary": "猫の話をした。" * 80}, "turns": TURNS,
     "result": {"summary_addition": "健太がカレーの話をした。けんと呼ぶことにした。"}},
    {"name": "malformed", "state": BASE, "turns": TURNS,
     "result": {"user_name": "null", "outdated": "1", "new_facts": "ユーザーは猫", "new_user_facts": [1, None, " ", "ユーザーはtoken abcdefghijklmnopqrstuvwxyz を持つ"], "summary_addition": None}},
    {"name": "bool_index_and_duplicates", "state": BASE, "turns": TURNS,
     "result": {"outdated": [True], "new_facts": ["ユーザーは猫を飼っている", "ユーザーはカレーを食べた", "ユーザーはカレーを食べた"],
                "new_user_facts": ["ユーザーは東京に住んでいる", "ユーザーは土曜が休み"]}},
]


class FakeRecorder:
    """記録係の代わり。依頼のメッセージを取っておき、決めた答えを返す。"""

    keeps_going = False

    def __init__(self, result: dict) -> None:
        self.result = result
        self.messages: list[dict] = []

    def complete_json(self, model, messages, max_tokens, should_stop=lambda: False):
        self.messages = messages
        return self.result


def run(case: dict, tmp: Path) -> dict:
    d = tmp / case["name"]
    d.mkdir()
    st = case["state"]
    user = UserProfile(d / "user.json")
    user.set_name(st["user_name"])
    user.set_facts(st["user_facts"])
    c = Companion(None, path=d / "companion.json", user=user, max_facts=40)
    c.profile.update({"user_call": st["user_call"], "ai_name": st["ai_name"], "user_name": st["user_name"]})
    c.memory = {"facts": list(st["facts"]), "summary": st["summary"]}
    c.history = [m for t in case["turns"] for m in ({"role": "user", "content": t["user"], "at": t["at"]},
                                                     {"role": "assistant", "content": t["reply"], "at": t["at"]})]
    c._unmemorized = len(case["turns"])
    rec = FakeRecorder(case["result"])
    c._glean_batch("m", lambda: False, True, False, rec)
    p = c._profile()
    return {
        "name": case["name"], "state": st, "turns": case["turns"], "result": case["result"],
        "messages": rec.messages,
        "after": {"user_name": p["user_name"], "user_call": p["user_call"], "ai_name": p["ai_name"],
                  "user_facts": user.get_facts(), "facts": c.memory["facts"], "summary": c.memory["summary"]},
    }


with tempfile.TemporaryDirectory() as t:
    out = [run(case, Path(t)) for case in CASES]
with open(sys.argv[2], "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print(f"{len(out)} cases -> {sys.argv[2]}")
