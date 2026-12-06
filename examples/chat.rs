//! 手元の LLM に、koewa-suite と同じプロンプトで返答を頼む（会話を順に続ける）。最初の断片までの時間と全体の時間を出す。
//! cargo run --release --example chat -- [--backend llama|ollama] [--model 名前] [--url URL] [--max-tokens 120]
//!     [--prefill] [--cancel-after-ms N] [--short] [--own-views] [--ago-days N] [--at H:MM] [--mood] [--reflect] [--weather 緯度,経度[,地名]] <発話> [<発話> ...]
//! - llama（既定）: llama-server を起動して使う（動いていればそれを使う。自分で起動したものは終わりに止める）。--model は Ollama の名前か .gguf
//! - ollama: 手元の Ollama に頼む
//! - --prefill: 返答を頼む前に、発言の前半だけで依頼を読ませておく（相手が話している途中の文字起こしで先読みする場面をまねる）
//! - --cancel-after-ms: 最初の断片からその時間で取り消し、抜けるまでの時間を出す
//! - --short / --own-views: koewa-core だけのルール（短い返事・自分の気持ちと意見）を入れる
//! - --ago-days: 最初の往復を N 日前の会話にし、時間の流れの注を添える（2 つ目の発話が、久しぶりに話しかけた場面になる）
//! - --mood: 心（気分・相手との距離）を持たせ、発話ごとに反応させて内面の注を添える（--at があれば眠気も効かせる）
//! - --reflect: 最後に会話を振り返らせ（--mood の心で）、答えと、そのあとの内面の注を出す
//! - 発話の間に @then を置くと、そこまでを振り返らせ（--mood のとき）、3 日進めて続ける（時間の流れの注と境目の印も添える）
//! - --weather 緯度,経度[,地名]: 始める前に Open-Meteo から予報を 1 回取り、天気の注を毎回添える（--at の時刻に合わせる。--at 3:30 で夜中の「明日」）
//! - --at: 今日のその時刻に話し始めたことにし、体の感じの注（[body] の既定の寝る・起きる時刻）を添える。発話は 1 分おき
use anyhow::{Context, Result, bail};
use koewa_core::llm::chat::{CHAT_REPEAT_PENALTY, CHAT_TEMPERATURE, ChatBackend, ChatRequest, DEFAULT_MAX_TOKENS, Message, Role};
use koewa_core::llm::http::CancelToken;
use koewa_core::llm::llama_server::{DEFAULT_LOAD_TIMEOUT, LlamaServer, LlamaServerSettings};
use koewa_core::llm::ollama::{DEFAULT_OLLAMA_URL, OllamaClient};
use koewa_core::llm::prompt::{
    DEFAULT_HISTORY_STEP, DEFAULT_HISTORY_TURNS, LocalTime, Memory, Profile, PromptOptions, build_messages, history_window,
};
use koewa_core::config::BodyConfig;
use koewa_core::llm::body::{NeedsPacer, body_note, current_needs};
use koewa_core::llm::body::NeedKind;
use koewa_core::llm::memory::{JSON_TEMPERATURE, parse_json_object};
use koewa_core::llm::psyche::{Psyche, REFLECT_MAX_TOKENS, reflect_messages};
use koewa_core::llm::timeline::{break_mark, conversation_bounds, timeline_note};
use koewa_core::llm::weather::{Forecast, fetch_forecast, format_note};
use std::io::Write;
use std::time::{Duration, Instant};

/// @then で進める日数
const THEN_DAYS: i64 = 3;

/// それまでの会話を振り返らせて当てはめる
fn reflect_now(client: &dyn ChatBackend, model: &str, repeat_penalty: Option<f64>, p: &mut Psyche, history: &[Message], now: f64) -> Result<()> {
    let turns: Vec<(String, String)> = history.chunks(2).map(|m| (m[0].content.clone(), m.get(1).map(|a| a.content.clone()).unwrap_or_default())).collect();
    let (msgs, conversation) = reflect_messages(p, "自分", &turns);
    let req = ChatRequest { model, messages: &msgs, max_tokens: REFLECT_MAX_TOKENS, temperature: JSON_TEMPERATURE, repeat_penalty, json: true, slot: None, stop: &[] };
    let t = Instant::now();
    let out = client.stream_chat(&req, &CancelToken::new(), &mut |_| Ok(()))?;
    println!("振り返り {:.1} 秒: {}", t.elapsed().as_secs_f64(), out.text);
    let got = p.apply_reflection(&parse_json_object(&out.text)?, &conversation, now);
    println!("当てはめ: {got:?}・{}", p.summary());
    Ok(())
}

fn request<'a>(model: &'a str, messages: &'a [Message], max_tokens: u32, repeat_penalty: Option<f64>) -> ChatRequest<'a> {
    ChatRequest { model, messages, max_tokens, temperature: CHAT_TEMPERATURE, repeat_penalty, json: false, slot: None, stop: &[] }
}

/// --weather の「緯度,経度[,地名]」から予報を 1 回取る（予報, 地名）。取れなければ、理由を出して天気なしで続ける
fn weather_forecast(arg: &str) -> Option<(Forecast, String)> {
    let got = (|| -> Result<(Forecast, String)> {
        let mut it = arg.splitn(3, ',').map(str::trim);
        let lat: f64 = it.next().unwrap_or_default().parse().with_context(|| format!("--weather の緯度が数字でない: {arg}"))?;
        let lon: f64 = it.next().unwrap_or_default().parse().with_context(|| format!("--weather の経度が数字でない: {arg}"))?;
        Ok((fetch_forecast(lat, lon)?, it.next().unwrap_or_default().to_string()))
    })();
    got.map_err(|e| eprintln!("天気なしで続ける: {e:#}")).ok()
}

fn main() -> Result<()> {
    tracing_subscriber::fmt().with_writer(std::io::stderr).init();
    let (mut backend, mut model, mut url, mut max_tokens, mut prefill, mut cancel_after) =
        ("llama".to_string(), None::<String>, None::<String>, DEFAULT_MAX_TOKENS, false, None::<u64>);
    let mut opt = PromptOptions::default();
    let mut lines = Vec::new();
    let mut ago_days = None::<i64>;
    let mut at = None::<chrono::NaiveTime>;
    let mut mood = None::<Psyche>;
    let mut reflect = false;
    let mut weather_at = None::<String>;
    let mut it = std::env::args().skip(1);
    while let Some(x) = it.next() {
        let mut val = || it.next().ok_or_else(|| anyhow::anyhow!("{x} の値が無い"));
        match x.as_str() {
            "--backend" => backend = val()?,
            "--model" => model = Some(val()?),
            "--url" => url = Some(val()?),
            "--max-tokens" => max_tokens = val()?.parse()?,
            "--prefill" => prefill = true,
            "--short" => opt.short_replies = true,
            "--own-views" => opt.own_views = true,
            "--cancel-after-ms" => cancel_after = Some(val()?.parse()?),
            "--ago-days" => ago_days = Some(val()?.parse()?),
            "--mood" => mood = Some(Psyche::default()),
            "--reflect" => reflect = true,
            "--weather" => weather_at = Some(val()?),
            "--at" => at = Some(chrono::NaiveTime::parse_from_str(&val()?, "%H:%M")?),
            _ if x.starts_with("--") => bail!("知らない引数: {x}"),
            _ => lines.push(x),
        }
    }
    if lines.is_empty() {
        bail!("使い方: chat [--backend llama|ollama] [--model 名前] [--url URL] [--max-tokens N] [--prefill] [--cancel-after-ms N] [--short] [--own-views] [--ago-days N] [--at H:MM] [--mood] [--reflect] [--weather 緯度,経度[,地名]] <発話> ...");
    }
    let weather = weather_at.as_deref().and_then(weather_forecast);
    let t = Instant::now();
    // llama-server は drop で止まるので、最後まで持っておく
    let mut _server = None;
    let (client, model): (Box<dyn ChatBackend>, String) = match backend.as_str() {
        "llama" => {
            let mut s = LlamaServerSettings { log_path: Some(std::env::temp_dir().join("koewa-llama-server.log")), ..LlamaServerSettings::default() };
            if let Some(m) = model.clone() {
                s.model = m;
            }
            let mut server = LlamaServer::start(s)?;
            let waited = server.wait_ready(DEFAULT_LOAD_TIMEOUT)?;
            println!("llama-server の準備 {:.1} 秒（{}{}）", waited.as_secs_f64(), server.settings.model, if server.owned() { "" } else { "・使い回し" });
            let c = Box::new(server.client.clone());
            let m = server.settings.model.clone();
            _server = Some(server);
            (c, m)
        }
        "ollama" => {
            let c = OllamaClient::new(url.as_deref().unwrap_or(DEFAULT_OLLAMA_URL))?;
            let m = model.unwrap_or_else(|| "elyza-jp:8b".into());
            if !c.list_models()?.contains(&m) {
                bail!("{m} が Ollama に無い（ollama list で確かめる）");
            }
            c.warm(&m)?;
            println!("Ollama の読み込み {:.1} 秒（{m}）", t.elapsed().as_secs_f64());
            (Box::new(c), m)
        }
        b => bail!("--backend は llama か ollama: {b}"),
    };
    // koewa-suite は llama-server に repeat_penalty を渡さない
    let repeat_penalty = (backend == "ollama").then_some(CHAT_REPEAT_PENALTY);

    let (profile, memory) = (Profile::default(), Memory::default());
    let mut history: Vec<Message> = Vec::new();
    let mut times = Vec::new();
    let mut pacer = NeedsPacer::default();
    let schedule = BodyConfig::default().schedule();
    let started = chrono::Local::now().naive_local();
    let started = at.map_or(started, |t| started.date().and_time(t));
    let mut shift = chrono::Duration::zero();
    let mut break_at = None::<usize>;
    for (i, line) in lines.iter().enumerate() {
        if line == "@then" {
            let secs = (chrono::Local::now().naive_local() + shift).and_utc().timestamp() as f64;
            if let Some(p) = mood.as_mut() {
                reflect_now(&*client, &model, repeat_penalty, p, &history, secs)?;
            }
            shift += chrono::Duration::days(THEN_DAYS);
            break_at = Some(history.len());
            println!("== {THEN_DAYS} 日後");
            continue;
        }
        let recent = history_window(&history, 0, DEFAULT_HISTORY_TURNS, DEFAULT_HISTORY_STEP);
        let mut now = LocalTime::now();
        let mut wall = chrono::Local::now().naive_local() + shift;
        let mut recent = recent.to_vec();
        let mut notes = Vec::new();
        let mut sleepiness = 0.0;
        if at.is_some() {
            use chrono::Timelike;
            wall = started + chrono::Duration::minutes(i as i64);
            (now.hour, now.minute) = (wall.hour(), wall.minute());
            let needs = current_needs(wall, started, &schedule);
            sleepiness = needs.iter().find(|n| n.kind == NeedKind::Sleepy).map_or(0.0, |n| n.strength);
            let elapsed = (wall - started).num_seconds() as f64;
            let picked = pacer.pick(&needs, elapsed);
            if let Some(n) = picked {
                pacer.told(n.kind, elapsed);
            }
            notes.extend(Some(body_note("自分", picked, &needs)).filter(|n| !n.is_empty()));
            for n in &notes {
                println!("  [注] {n}");
            }
        }
        if let Some(p) = mood.as_mut() {
            let secs = (wall.and_utc().timestamp()) as f64;
            let events = p.perceive(line, "", i as u64, None, secs);
            let note = p.note("自分", "相手", line, sleepiness, secs, true);
            println!("  [心] {events:?}・{}・{}", p.summary(), note.lines().nth(1).unwrap_or_default());
            notes.insert(0, note);
        }
        if ago_days.is_some() || break_at.is_some() {
            let (start, previous) = conversation_bounds(&times, wall);
            // 前回の会話は、最初の往復（--ago-days）か @then の前。窓が小さいので、履歴は全部入っている
            if let Some(prev) = previous {
                recent.insert(break_at.unwrap_or(2).min(recent.len()), Message::new(Role::System, break_mark(prev, start)));
            }
            notes.extend(Some(timeline_note(&times, wall)).filter(|n| !n.is_empty()));
            for n in recent.iter().filter(|m| m.role == Role::System).map(|m| &m.content).chain(&notes) {
                println!("  [注] {}", n.replace('\n', " / "));
            }
        }
        // 天気は時間の流れの注のすぐ後（talk.rs と同じ）
        // 会話の時刻（--at・@then で進めたもの）に合わせて作る
        let secs = wall.and_local_timezone(chrono::Local).earliest().map_or(0.0, |t| t.timestamp() as f64);
        if let Some(w) = weather.as_ref().map(|(f, place)| format_note(f, place, secs)).filter(|w| !w.is_empty()) {
            notes.push(w.clone());
            println!("  [天気] {}", w.replace('\n', " / "));
        }
        if prefill {
            let half: String = line.chars().take(line.chars().count() / 2).collect();
            let msgs = build_messages(&profile, &memory, &opt, &recent, &half, &now, &[], &[]);
            let t = Instant::now();
            let done = client.prefill(&request(&model, &msgs, max_tokens, repeat_penalty), &CancelToken::new())?;
            println!("  先読み（{half:?}）{:.0} ms{}", t.elapsed().as_secs_f64() * 1e3, done.map_or("・未対応".to_string(), |s| format!("・読んだ {}・使い回し {}", s.read, s.cached)));
        }
        let msgs = build_messages(&profile, &memory, &opt, &recent, line, &now, &[], &notes);
        let cancel = CancelToken::new();
        let t = Instant::now();
        let (mut first, mut cancelled_at) = (None, None);
        print!("相手: {line}\nAI  : ");
        let out = client.stream_chat(&request(&model, &msgs, max_tokens, repeat_penalty), &cancel, &mut |p| {
            print!("{p}");
            std::io::stdout().flush()?;
            let now = t.elapsed();
            let f = *first.get_or_insert(now);
            if let Some(ms) = cancel_after
                && cancelled_at.is_none()
                && now >= f + Duration::from_millis(ms)
            {
                cancel.cancel();
                cancelled_at = Some(Instant::now());
            }
            Ok(())
        })?;
        println!();
        let total = t.elapsed();
        let first = first.unwrap_or(total);
        print!("  最初の断片 {:.0} ms・全体 {:.0} ms・{} トークン・{:?}", first.as_secs_f64() * 1e3, total.as_secs_f64() * 1e3, out.eval_count, out.finish);
        if out.eval_count > 0 && total > first {
            print!("・{:.1} トークン/秒", out.eval_count as f64 / (total - first).as_secs_f64());
        }
        if let Some(c) = cancelled_at {
            print!("・取り消してから {:.1} ms で抜けた", c.elapsed().as_secs_f64() * 1e3);
        }
        println!();
        history.push(Message::new(Role::User, line.clone()));
        history.push(Message::new(Role::Assistant, out.text));
        times.push(wall - chrono::Duration::days(if i == 0 { ago_days.unwrap_or(0) } else { 0 }));
    }
    if let Some(p) = mood.as_mut().filter(|_| reflect) {
        let now = (chrono::Local::now().naive_local() + shift).and_utc().timestamp() as f64;
        reflect_now(&*client, &model, repeat_penalty, p, &history, now)?;
        if let Some(last) = lines.last() {
            println!("次の依頼の注:\n{}", p.note("自分", "相手", last, 0.0, now, false));
        }
    }
    Ok(())
}
