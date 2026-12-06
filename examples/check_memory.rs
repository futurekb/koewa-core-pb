//! 記憶の整理を koewa-suite と比べる（依頼のメッセージと、答えを当てはめた後の記憶）。
//! python -I tools/dump_memory_ref.py <koewa-suite> memory_ref.json
//! cargo run --example check_memory -- memory_ref.json
use anyhow::{Context, Result, bail};
use koewa_core::llm::memory::{MemoryState, Turn, apply_glean, batch, glean_request};
use serde_json::Value;

fn strings(v: &Value) -> Vec<String> {
    v.as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default()
}

fn text(v: &Value, key: &str) -> String {
    v[key].as_str().unwrap_or_default().to_string()
}

fn state(v: &Value) -> MemoryState {
    MemoryState {
        user_name: text(v, "user_name"),
        user_call: text(v, "user_call"),
        ai_name: text(v, "ai_name"),
        user_facts: strings(&v["user_facts"]),
        facts: strings(&v["facts"]),
        summary: text(v, "summary"),
    }
}

/// 最初に違う所を見せる
fn first_diff(a: &str, b: &str) -> String {
    let i = a.chars().zip(b.chars()).take_while(|(x, y)| x == y).count();
    let near = |s: &str| s.chars().skip(i.saturating_sub(20)).take(60).collect::<String>();
    format!("{i} 文字目から\n  Rust:   {:?}\n  Python: {:?}", near(a), near(b))
}

fn main() -> Result<()> {
    let path = std::env::args().nth(1).context("使い方: check_memory <memory_ref.json>")?;
    let cases: Vec<Value> = serde_json::from_str(&std::fs::read_to_string(&path)?)?;
    let mut bad = 0;
    for c in &cases {
        let name = c["name"].as_str().unwrap_or("?");
        let turns: Vec<Turn> = c["turns"]
            .as_array()
            .context("turns")?
            .iter()
            .map(|t| Turn { user: text(t, "user"), reply: text(t, "reply"), at: t["at"].as_f64().unwrap_or_default() })
            .collect();
        let mut st = state(&c["state"]);
        let req = glean_request(&st, batch(&turns));
        let want = c["messages"].as_array().context("messages")?;
        let mut ok = want.len() == req.messages.len();
        for (m, w) in req.messages.iter().zip(want) {
            if m.role.as_str() != w["role"].as_str().unwrap_or_default() || m.content != text(w, "content") {
                println!("[{name}] 依頼が違う: {}", first_diff(&m.content, &text(w, "content")));
                ok = false;
            }
        }
        let result = c["result"].as_object().context("result")?;
        apply_glean(&mut st, result, &req);
        let after = state(&c["after"]);
        if st != after {
            println!("[{name}] 結果が違う\n  Rust:   {st:?}\n  Python: {after:?}");
            ok = false;
        }
        println!("{} {name}", if ok { "一致" } else { "不一致" });
        bad += usize::from(!ok);
    }
    if bad > 0 {
        bail!("{bad}/{} 件が違う", cases.len());
    }
    println!("{} 件すべて一致", cases.len());
    Ok(())
}
