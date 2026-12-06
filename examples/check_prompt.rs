//! tools/dump_prompt_ref.py が書いた koewa-suite のプロンプトと、src/llm/prompt.rs の出力を 1 文字ずつ比べる。
//! cargo run --example check_prompt -- <prompt_ref.json>
use anyhow::{Result, bail};
use koewa_core::llm::prompt::{LocalTime, Memory, Profile, asks_about_ai, build_system_prompt, datetime_note, facts_note, select_facts};
use serde_json::Value;

fn strs(v: &Value) -> Vec<String> {
    v.as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default()
}

fn s(v: &Value, k: &str) -> String {
    v[k].as_str().unwrap_or("").to_string()
}

/// 最初に違う位置の前後を見せる
fn show_diff(got: &str, want: &str) -> String {
    let (g, w): (Vec<char>, Vec<char>) = (got.chars().collect(), want.chars().collect());
    let i = g.iter().zip(&w).take_while(|(a, b)| a == b).count();
    let lo = i.saturating_sub(30);
    let cut = |v: &[char]| v[lo.min(v.len())..(i + 30).min(v.len())].iter().collect::<String>();
    format!("{i} 文字目から違う\n  got : {:?}\n  want: {:?}", cut(&g), cut(&w))
}

fn main() -> Result<()> {
    let path = std::env::args().nth(1).ok_or_else(|| anyhow::anyhow!("使い方: check_prompt <prompt_ref.json>"))?;
    let r: Value = serde_json::from_str(&std::fs::read_to_string(&path)?)?;
    let (mut ok, mut bad) = (0, 0);
    let mut check = |what: &str, got: String, want: String| {
        if got == want {
            ok += 1;
        } else {
            bad += 1;
            println!("違う: {what}\n{}", show_diff(&got, &want));
        }
    };
    for (i, c) in r["system"].as_array().into_iter().flatten().enumerate() {
        let p = &c["profile"];
        let profile = Profile {
            ai_name: s(p, "ai_name"),
            first_person: s(p, "first_person"),
            relationship: s(p, "relationship"),
            personality: s(p, "personality"),
            tone: s(p, "tone"),
            quirks: s(p, "quirks"),
            background: s(p, "background"),
            user_name: s(p, "user_name"),
            user_call: s(p, "user_call"),
            examples: s(p, "examples"),
        };
        let memory = Memory { facts: strs(&c["memory"]["facts"]), summary: s(&c["memory"], "summary"), user_facts: strs(&c["user_facts"]), faded: Vec::new() };
        let got = build_system_prompt(&profile, &memory, c["voice_input"] == true, c["include_facts"] == true);
        check(&format!("system[{i}]"), got, s(c, "want"));
    }
    for c in r["datetime"].as_array().into_iter().flatten() {
        let t: Vec<i64> = c["t"].as_array().into_iter().flatten().filter_map(|x| x.as_i64()).collect();
        let lt = LocalTime { year: t[0] as i32, month: t[1] as u32, day: t[2] as u32, weekday: t[3] as usize, hour: t[4] as u32, minute: t[5] as u32 };
        check(&format!("datetime {t:?}"), datetime_note(&lt), s(c, "want"));
    }
    for c in r["facts_note"].as_array().into_iter().flatten() {
        check("facts_note", facts_note(&strs(&c["facts"])), s(c, "want"));
    }
    for c in r["select"].as_array().into_iter().flatten() {
        let got = select_facts(&strs(&c["facts"]), &s(c, "query"), c["limit"].as_u64().unwrap_or(0) as usize);
        check(&format!("select {:?} {}", s(c, "query"), c["limit"]), got.join("|"), strs(&c["want"]).join("|"));
    }
    for c in r["about"].as_array().into_iter().flatten() {
        let got = asks_about_ai(&s(c, "text"), &s(c, "name"));
        check(&format!("about {:?}", s(c, "text")), got.to_string(), c["want"].to_string());
    }
    println!("一致 {ok}・不一致 {bad}");
    if bad > 0 {
        bail!("{bad} 件が koewa-suite と違う");
    }
    Ok(())
}
