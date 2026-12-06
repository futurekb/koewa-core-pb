"""koewa-suite のプロンプトの部品（build_system_prompt・datetime_note・facts_note・select_facts・asks_about_ai）の出力を書き出す。
candle 版の src/llm/prompt.rs が 1 文字も違わないかを確かめるため（examples/check_prompt.rs で比べる）。
使い方: python -I tools/dump_prompt_ref.py <koewa-suite> <出力.json>
"""
import json
import sys
import time

sys.path.insert(0, sys.argv[1])
import voice_suite.remote.companion as c

PROFILES = [
    {},
    {"tone": "関西弁のタメ口", "user_name": "健太", "user_call": "けん", "background": "ゲームが好き。\n夜型。",
     "examples": "- 相手「眠い」→「はよ寝や」", "first_person": "うち"},
    {"ai_name": "", "relationship": "", "first_person": "", "quirks": "", "tone": ""},
]
MEMORIES = [
    {},
    {"facts": ["10/8（木）: ユーザーは土曜に出張する", "ユーザーは猫を飼っている"], "summary": "猫の話をした。"},
    {"facts": ["ユーザーはラーメンが好き"], "summary": ""},
]
USER_FACTS = [[], ["ユーザーはオレンジ色が好き", "ユーザーは大阪に住んでいる"]]
TIMES = [(2026, 11, 28, h, 7) for h in (0, 4, 5, 8, 11, 12, 13, 18, 23)] + [(2026, 1, 5, 9, 59)]
FACTS = [
    "ユーザーは猫を飼っている", "ユーザーはラーメンが好き", "ユーザーは来週出張する", "ユーザーは雨が苦手",
    "ユーザーは今日カレーを食べた", "ユーザーはゲームのボスに苦戦している", "ユーザーは最近ジムに通い始めた",
    "10/8（木）: ユーザーは土曜に激辛カレーを食べに行く", "ユーザーは妹がいる", "ユーザーは朝が弱い",
    "ユーザーは猫の名前をミケにした", "ユーザーは辛いものにハマっている", "ユーザーは大阪出身",
    "ユーザーは映画が好き", "ユーザーは週末に海へ行きたい", "",
]
QUERIES = ["今日ラーメン食べた", "猫がかわいい", "何の話してたっけ", "最近カレーばっかり", "週末どこ行こうかな\n海もいいな"]
ABOUT = ["今日は何してた？", "ひよりちゃんはどう？", "ラーメン食べた", "君は？", "週末はどうだった", "ひよりの好きな色"]


def main() -> None:
    out = {"system": [], "datetime": [], "facts_note": [], "select": [], "about": []}
    for p in PROFILES:
        for m in MEMORIES:
            for uf in USER_FACTS:
                for voice in (True, False):
                    for inc in (True, False):
                        out["system"].append({
                            "profile": {**c.PROFILE_DEFAULTS, **p}, "memory": m, "user_facts": uf,
                            "voice_input": voice, "include_facts": inc,
                            "want": c.build_system_prompt(p, m, voice_input=voice, include_facts=inc, user_facts=uf),
                        })
    for y, mo, d, h, mi in TIMES:
        now = time.mktime((y, mo, d, h, mi, 0, 0, 0, -1))
        t = time.localtime(now)
        out["datetime"].append({"t": [y, mo, d, t.tm_wday, h, mi], "want": c.datetime_note(now)})
    for facts in ([], FACTS[:2], FACTS[6:9]):
        out["facts_note"].append({"facts": facts, "want": c.facts_note(facts)})
    for q in QUERIES:
        for limit in (3, 6, 12):
            out["select"].append({"facts": FACTS, "query": q, "limit": limit, "want": c.select_facts(FACTS, q, limit)})
    for a in ABOUT:
        out["about"].append({"text": a, "name": "ひより", "want": c.asks_about_ai(a, "ひより")})
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print({k: len(v) for k, v in out.items()})


if __name__ == "__main__":
    main()
