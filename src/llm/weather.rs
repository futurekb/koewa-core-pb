//! 天気を、依頼の注に添える（[weather]）。取り方と間隔は koewa-suite の `weather.py` から移し、注の中身は人の聞き方に合わせて変えた。
//!
//! LLM には窓が無いので、天気を聞かれると作り話をするしかない（dist の会話で「ちょっと調べてみるね」と言った）。
//! Open-Meteo（https://open-meteo.com）は API キーが要らない。外に出るのは設定した緯度・経度だけで、
//! 小数 2 桁（約 1 km）に丸める。市くらいの粗さにしたいなら、設定でさらに丸める。
//! 返答は通信を待たない: `WeatherSource::note` は手元の予報から注を作り、古ければ裏のスレッドで取り直す。
//! WEATHER_STALE_SEC より古い予報は使わない（通信が切れていても、昨日の晴れを今の天気として伝えない）。
//!
//! 注は、話している時刻に合わせて作る（ユーザの要望、2026-11-29）:
//! - 「今の天気」は、今からこの先 2 時間のこと（1 時間ごとの予報）。
//! - 「明日」は、雨や雪が降るか（何時ごろか）と、服装を決めるための寒さ・暑さ（最高・最低・体感）。
//! - 夜中（DAY_ROLLOVER_HOUR 時より前）に起きて話しているときの「明日」は、寝て起きたあとの日（暦の上では今日）。

use anyhow::{Context, Result};
use chrono::{Duration as Span, NaiveDate, NaiveDateTime, Timelike};
use serde_json::Value;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

const OPEN_METEO_URL: &str = "https://api.open-meteo.com/v1/forecast";
/// この間を空けて取り直す
pub const WEATHER_REFRESH_SEC: f64 = 30.0 * 60.0;
/// 取れなかったら、この間を空けてから次を試す
pub const WEATHER_RETRY_SEC: f64 = 5.0 * 60.0;
/// これより古い予報は添えない
pub const WEATHER_STALE_SEC: f64 = 3.0 * 60.0 * 60.0;
/// 1 回の問い合わせの上限
const WEATHER_TIMEOUT: Duration = Duration::from_secs(5);
/// 緯度・経度を丸める桁
const COORD_DECIMALS: i32 = 2;
/// 予報を取る日数（今日と明日。夜中の「明日」は今日なので 2 日で足りる）
const FORECAST_DAYS: usize = 2;
/// この時刻（時）より前は、まだ前の日の夜。「明日」は寝て起きたあとの日（暦の上では今日）
pub use super::timeline::DAY_ROLLOVER_HOUR;
/// 「今の天気」で見る、この先の時間（時間）
const NEXT_HOURS: i64 = 2;
/// 1 日の時間
const HOURS_PER_DAY: u32 = 24;
/// 明日の雨や雪を見る時間の始まり（時）。寝ている明け方の雨で、出かける時間の話をしない
const AWAKE_FROM_HOUR: u32 = 6;
/// 雨や雪の時間を、続いた区切りでいくつまで書くか
const MAX_WET_RUNS: usize = 3;
/// UTC からのずれの上限（秒）。これを超える値は読み違いとみなす
const MAX_UTC_OFFSET_SEC: i64 = 18 * 3600;
/// 今の観測を今の天気として使う、時刻のずれの上限（分）。これより離れたら 1 時間ごとの予報を使う
const CURRENT_FRESH_MIN: i64 = 60;
/// 降水確率がこれ以上の時間は、雨や雪が降りそうとみなす（%）
const WET_LIKELY_PCT: f64 = 50.0;
/// 降水（霧雨・雨・雪・にわか雨・雷雨）の天気コードの下限（WMO。51 から上はすべて降水）
const WET_CODE_MIN: i64 = 51;
/// 雪の天気コード
const SNOW_CODES: [i64; 6] = [71, 73, 75, 77, 85, 86];
/// 1 時間ごとの予報の時刻の書き方
const HOUR_FORMAT: &str = "%Y-%m-%dT%H:%M";
/// 1 日の予報の日付の書き方
const DATE_FORMAT: &str = "%Y-%m-%d";
/// ログに出す天気の長さ（文字）
const LOG_CHARS: usize = 120;

/// WMO の天気コード（Open-Meteo の `weather_code`）
pub fn weather_label(code: i64) -> &'static str {
    match code {
        0 => "快晴",
        1 => "晴れ",
        2 => "晴れ時々くもり",
        3 => "くもり",
        45 | 48 => "霧",
        51 => "弱い霧雨",
        53 => "霧雨",
        55 => "強い霧雨",
        56 | 57 => "着氷性の霧雨",
        61 => "小雨",
        63 => "雨",
        65 => "大雨",
        66 | 67 => "着氷性の雨",
        71 => "小雪",
        73 => "雪",
        75 => "大雪",
        77 => "霧雪",
        80 | 81 => "にわか雨",
        82 => "激しいにわか雨",
        85 => "にわか雪",
        86 => "激しいにわか雪",
        95 => "雷雨",
        96 | 99 => "ひょうを伴う雷雨",
        _ => "",
    }
}

fn label(code: Option<i64>) -> &'static str {
    code.map_or("", weather_label)
}

/// 1 時間の予報
#[derive(Debug, Clone, PartialEq)]
pub struct Hour {
    /// その地点の時刻
    pub at: NaiveDateTime,
    pub code: Option<i64>,
    pub temp: Option<f64>,
    /// 降水確率（%）
    pub rain: Option<f64>,
}

impl Hour {
    fn wet(&self) -> bool {
        self.rain.is_some_and(|r| r >= WET_LIKELY_PCT) || self.code.is_some_and(|c| c >= WET_CODE_MIN)
    }

    fn snow(&self) -> bool {
        self.code.is_some_and(|c| SNOW_CODES.contains(&c))
    }
}

/// 1 日の予報
#[derive(Debug, Clone, PartialEq)]
pub struct Day {
    pub date: NaiveDate,
    pub code: Option<i64>,
    pub high: Option<f64>,
    pub low: Option<f64>,
    /// 体感の最高・最低
    pub feel_high: Option<f64>,
    pub feel_low: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Forecast {
    /// その地点の UTC からのずれ（秒）
    pub utc_offset_sec: i64,
    /// 今の観測の時刻（その地点の時刻）
    pub now_at: Option<NaiveDateTime>,
    pub now_code: Option<i64>,
    pub now_temp: Option<f64>,
    pub now_feel: Option<f64>,
    pub hours: Vec<Hour>,
    pub days: Vec<Day>,
}

/// Open-Meteo の JSON（current・hourly・daily）を Forecast に。無い・読めない項目は None（その時間・日は飛ばす）
pub fn parse_forecast(data: &Value) -> Forecast {
    let col = |path: &str| data.pointer(path).and_then(Value::as_array).cloned().unwrap_or_default();
    let num = |values: &[Value], i: usize| values.get(i).and_then(Value::as_f64);
    let code = |values: &[Value], i: usize| num(values, i).map(|c| c as i64);
    let (times, h_codes, h_temps, h_rain) = (col("/hourly/time"), col("/hourly/weather_code"), col("/hourly/temperature_2m"), col("/hourly/precipitation_probability"));
    let hours: Vec<Hour> = (0..times.len())
        .filter_map(|i| {
            let at = NaiveDateTime::parse_from_str(times[i].as_str()?, HOUR_FORMAT).ok()?;
            Some(Hour { at, code: code(&h_codes, i), temp: num(&h_temps, i), rain: num(&h_rain, i) })
        })
        .collect();
    let (dates, d_codes, highs, lows) = (col("/daily/time"), col("/daily/weather_code"), col("/daily/temperature_2m_max"), col("/daily/temperature_2m_min"));
    let (feel_highs, feel_lows) = (col("/daily/apparent_temperature_max"), col("/daily/apparent_temperature_min"));
    let days: Vec<Day> = (0..dates.len())
        .filter_map(|i| {
            let date = NaiveDate::parse_from_str(dates[i].as_str()?, DATE_FORMAT).ok()?;
            Some(Day { date, code: code(&d_codes, i), high: num(&highs, i), low: num(&lows, i), feel_high: num(&feel_highs, i), feel_low: num(&feel_lows, i) })
        })
        .collect();
    if hours.len() < times.len() || days.len() < dates.len() {
        tracing::warn!("天気の予報の時刻を読めない所を飛ばした（1 時間ごと {}/{}・1 日ごと {}/{}）", hours.len(), times.len(), days.len(), dates.len());
    }
    let utc_offset_sec = match data.get("utc_offset_seconds").and_then(Value::as_i64) {
        Some(s) if s.abs() <= MAX_UTC_OFFSET_SEC => s,
        got => {
            let pc = chrono::Local::now().offset().local_minus_utc() as i64;
            tracing::warn!("天気の地点の時差を読めない（{got:?}）ので、この PC の時差（{pc} 秒）で読む");
            pc
        }
    };
    let current = |name: &str| data.pointer(&format!("/current/{name}")).and_then(Value::as_f64);
    Forecast {
        utc_offset_sec,
        now_at: data.pointer("/current/time").and_then(Value::as_str).and_then(|s| NaiveDateTime::parse_from_str(s, HOUR_FORMAT).ok()),
        now_code: current("weather_code").map(|c| c as i64),
        now_temp: current("temperature_2m"),
        now_feel: current("apparent_temperature"),
        hours,
        days,
    }
}

/// 丸めは Python の round と同じ（偶数への丸め）。+ 0.0 で「-0℃」にしない
fn deg(v: f64) -> String {
    format!("{}℃", v.round_ties_even() + 0.0)
}

fn pct(v: f64) -> String {
    format!("{}%", v.round_ties_even() + 0.0)
}

fn join_some(bits: &[Option<String>]) -> String {
    bits.iter().flatten().filter(|s| !s.is_empty()).cloned().collect::<Vec<_>>().join("・")
}

/// その時間の天気（例:「16時は小雨・10℃（降水確率60%）」）
fn hour_line(h: &Hour) -> String {
    let what = join_some(&[Some(label(h.code).to_string()), h.temp.map(deg)]);
    let rain = h.rain.map(|r| format!("（降水確率{}）", pct(r))).unwrap_or_default();
    format!("{}時は{what}{rain}", h.at.hour())
}

/// 続いた時間の終わり（時。日をまたいだ 0 時は 24 時と書く）
fn end_hour(first: &Hour, last: &Hour) -> u32 {
    let end = last.at + Span::hours(1);
    if end.date() > first.at.date() && end.hour() == 0 { HOURS_PER_DAY } else { end.hour() }
}

/// 雨や雪が降りそうな時間（例:「雨は9〜12時ごろと15時台（降水確率は最大80%）」）。
/// 降水確率も天気も 1 つも無ければ None（「心配なさそう」と言い切らない）
fn wet_line(hours: &[&Hour]) -> Option<String> {
    if !hours.iter().any(|h| h.rain.is_some() || h.code.is_some()) {
        return None;
    }
    let max = hours.iter().filter_map(|h| h.rain).reduce(f64::max).map(|r| format!("（降水確率は最大{}）", pct(r))).unwrap_or_default();
    let wet: Vec<&Hour> = hours.iter().copied().filter(|h| h.wet()).collect();
    if wet.is_empty() {
        return Some(format!("雨や雪の心配はなさそう{max}"));
    }
    let kind = match (wet.iter().any(|h| h.snow()), wet.iter().any(|h| !h.snow())) {
        (true, true) => "雨や雪",
        (true, false) => "雪",
        _ => "雨",
    };
    // 続いた時間ごとに分ける（間が空いているのに、ずっと降るように読ませない）
    let mut runs: Vec<(&Hour, &Hour)> = Vec::new();
    for h in &wet {
        match runs.last_mut() {
            Some((_, last)) if h.at == last.at + Span::hours(1) => *last = h,
            _ => runs.push((h, h)),
        }
    }
    let more = if runs.len() > MAX_WET_RUNS { "など" } else { "" };
    let spans: Vec<String> = runs
        .iter()
        .take(MAX_WET_RUNS)
        .map(|(a, b)| if a.at == b.at { format!("{}時台", a.at.hour()) } else { format!("{}〜{}時ごろ", a.at.hour(), end_hour(a, b)) })
        .collect();
    Some(format!("{kind}は{}{more}{max}", spans.join("と")))
}

/// 1 日の寒さ・暑さ（例:「最高15℃・最低5℃（体感は3〜14℃）」）
fn temp_line(d: &Day) -> String {
    let feel = match (d.feel_low, d.feel_high) {
        (Some(l), Some(h)) => format!("（体感は{}〜{}）", deg(l).trim_end_matches('℃'), deg(h)),
        _ => String::new(),
    };
    format!("{}{feel}", join_some(&[d.high.map(|h| format!("最高{}", deg(h))), d.low.map(|l| format!("最低{}", deg(l)))]))
}

fn md(date: NaiveDate) -> String {
    date.format("%-m/%-d").to_string()
}

/// now（UNIX 秒）のその地点の時刻
fn local_at(f: &Forecast, now: f64) -> Option<NaiveDateTime> {
    chrono::DateTime::from_timestamp(now as i64, 0)?.naive_utc().checked_add_signed(Span::try_seconds(f.utc_offset_sec)?)
}

fn sentence(head: &str, bits: &[Option<String>]) -> Option<String> {
    let body: Vec<&String> = bits.iter().flatten().filter(|s| !s.is_empty()).collect();
    (!body.is_empty()).then(|| format!("{head}: {}。", body.iter().map(|s| s.as_str()).collect::<Vec<_>>().join("。")))
}

/// 依頼に添える注（now の時刻に合わせる）。言うことが無ければ ""
pub fn format_note(f: &Forecast, place: &str, now: f64) -> String {
    let Some(local) = local_at(f, now) else {
        return String::new();
    };
    let hour_start = local.with_minute(0).and_then(|t| t.with_second(0)).unwrap_or(local);
    let night = local.hour() < DAY_ROLLOVER_HOUR;
    let mut lines = Vec::new();
    // 今と、この先 2 時間
    // 観測が古い（取り直せていない）ときは、1 時間ごとの予報のその時間を今の天気にする
    let observed = f.now_at.is_some_and(|t| (local - t).num_minutes().abs() <= CURRENT_FRESH_MIN);
    let now_bits = if observed {
        join_some(&[
            Some(label(f.now_code).to_string()),
            f.now_temp.map(|t| format!("{}{}", deg(t), f.now_feel.map(|v| format!("（体感{}）", deg(v))).unwrap_or_default())),
        ])
    } else {
        f.hours.iter().find(|h| h.at == hour_start).map(|h| join_some(&[Some(label(h.code).to_string()), h.temp.map(deg)])).unwrap_or_default()
    };
    let next: Vec<&Hour> = f.hours.iter().filter(|h| h.at > hour_start && h.at <= hour_start + Span::hours(NEXT_HOURS)).collect();
    if !now_bits.is_empty() || !next.is_empty() {
        let next_line = if next.is_empty() { String::new() } else { format!("この先は、{}。", next.iter().map(|h| hour_line(h)).collect::<Vec<_>>().join("、")) };
        let now_line = if now_bits.is_empty() { String::new() } else { format!("今（{}時）は{now_bits}。", local.hour()) };
        lines.push(format!("{now_line}{next_line}"));
    }
    // 今日のこの後（夜中は、この先 2 時間で足りる）
    let today = local.date();
    let rest: Vec<&Hour> = f.hours.iter().filter(|h| h.at > hour_start && h.at.date() == today).collect();
    if !night {
        let low = rest.iter().filter_map(|h| h.temp).reduce(f64::min).map(|t| format!("このあと最低{}", deg(t)));
        lines.extend(sentence(&format!("今日のこの後（〜{HOURS_PER_DAY}時）"), &[wet_line(&rest), low]));
    }
    // 明日（夜中なら、寝て起きたあとの今日の日付）。雨や雪は、起きている時間だけを見る
    let tomorrow = if night { today } else { today + Span::days(1) };
    if let Some(d) = f.days.iter().find(|d| d.date == tomorrow) {
        let day_hours: Vec<&Hour> = f.hours.iter().filter(|h| h.at.date() == tomorrow && h.at.hour() >= AWAKE_FROM_HOUR).collect();
        let when = if night { "。寝て起きたあと" } else { "" };
        let weather = join_some(&[Some(label(d.code).to_string()), Some(temp_line(d))]);
        lines.extend(sentence(&format!("明日（{}{when}）", md(tomorrow)), &[Some(weather), wet_line(&day_hours)]));
    }
    if lines.is_empty() {
        return String::new();
    }
    let place = if place.is_empty() { String::new() } else { format!("（{place}）") };
    let night_hint = if night {
        let d = md(tomorrow);
        format!("今は夜中なので、天気の話の「明日」は寝て起きたあとの{d}のこと（天気を「今日」と聞かれたときも、ふつうは同じ{d}のこと）。")
    } else {
        String::new()
    };
    format!(
        "# 天気{place}\n{}\n{night_hint}「今の天気」と聞かれたら、今からこの先 {NEXT_HOURS} 時間のことを答える。「明日の天気」と聞かれたら、雨や雪が降るか（何時ごろか）と、服装を決めるための寒さ・暑さを答える。天気・出かける・服装・体調の話のときだけ使い、毎回は触れない。",
        lines.join("\n")
    )
}

fn round_coord(v: f64) -> f64 {
    let k = 10f64.powi(COORD_DECIMALS);
    (v * k).round() / k
}

/// Open-Meteo に問い合わせる
pub fn fetch_forecast(lat: f64, lon: f64) -> Result<Forecast> {
    let agent: ureq::Agent = ureq::Agent::config_builder().timeout_global(Some(WEATHER_TIMEOUT)).build().into();
    let body = agent
        .get(OPEN_METEO_URL)
        .query("latitude", round_coord(lat).to_string())
        .query("longitude", round_coord(lon).to_string())
        .query("current", "temperature_2m,apparent_temperature,weather_code")
        .query("hourly", "temperature_2m,weather_code,precipitation_probability")
        .query("daily", "weather_code,temperature_2m_max,temperature_2m_min,apparent_temperature_max,apparent_temperature_min")
        .query("timezone", "auto")
        .query("forecast_days", FORECAST_DAYS.to_string())
        .call()
        .context("Open-Meteo に問い合わせられない")?
        .body_mut()
        .read_to_string()
        .context("Open-Meteo の答えを読めない")?;
    let data: Value = serde_json::from_str(&body).context("Open-Meteo の答えが JSON でない")?;
    Ok(parse_forecast(&data))
}

/// 問い合わせ（テストでは差し替える）
pub type Fetch = dyn Fn(f64, f64) -> Result<Forecast> + Send + Sync;

#[derive(Default)]
struct State {
    forecast: Option<Forecast>,
    fetched_at: f64,
    next_try: f64,
    busy: bool,
}

/// 手元に持つ予報。取り直しは裏のスレッドでして、呼んだ側を待たせない
#[derive(Clone)]
pub struct WeatherSource {
    lat: f64,
    lon: f64,
    place: String,
    fetch: Arc<Fetch>,
    state: Arc<Mutex<State>>,
    /// false なら、その場で取り直す（テスト）
    background: bool,
}

impl WeatherSource {
    pub fn new(lat: f64, lon: f64, place: &str) -> Self {
        Self::with_fetch(lat, lon, place, Arc::new(fetch_forecast), true)
    }

    pub fn with_fetch(lat: f64, lon: f64, place: &str, fetch: Arc<Fetch>, background: bool) -> Self {
        Self { lat, lon, place: place.to_string(), fetch, state: Arc::default(), background }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        // 取り直しのスレッドが落ちても、天気が無くなるだけにする
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// いまの注（無い・古すぎるなら ""）。取り直す頃なら、裏で取り直しを始める
    pub fn note(&self, now: f64) -> String {
        let due = {
            let mut s = self.lock();
            let due = !s.busy && now >= s.next_try && now - s.fetched_at >= WEATHER_REFRESH_SEC;
            s.busy |= due;
            due
        };
        if due {
            if self.background {
                let me = self.clone();
                let spawned = std::thread::Builder::new().name("weather".into()).spawn(move || me.refresh(now));
                if let Err(e) = spawned {
                    tracing::warn!("天気を取り直すスレッドを作れない: {e}");
                    let mut s = self.lock();
                    s.busy = false;
                    s.next_try = now + WEATHER_RETRY_SEC;
                }
            } else {
                self.refresh(now);
            }
        }
        let s = self.lock();
        match &s.forecast {
            Some(f) if now - s.fetched_at < WEATHER_STALE_SEC => format_note(f, &self.place, now),
            _ => String::new(),
        }
    }

    /// 取り直す。取れた時刻は、取り直しを始めた時刻にする（問い合わせは長くても WEATHER_TIMEOUT）
    fn refresh(&self, started: f64) {
        // panic しても busy を戻す（戻さないと、二度と取り直さない）
        let got = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let f = (self.fetch)(self.lat, self.lon)?;
            let note = format_note(&f, &self.place, started);
            Ok((f, note))
        }))
        .unwrap_or_else(|_| Err(anyhow::anyhow!("問い合わせか注づくりが panic した")));
        match got {
            Ok((f, note)) => {
                let shown: String = note.lines().skip(1).collect::<Vec<_>>().join(" ").chars().take(LOG_CHARS).collect();
                tracing::info!("天気を更新した: {shown}");
                let mut s = self.lock();
                (s.forecast, s.fetched_at, s.busy) = (Some(f), started, false);
            }
            Err(e) => {
                tracing::warn!("天気を取れなかった（{} 分後にもう一度）: {e:#}", (WEATHER_RETRY_SEC / 60.0) as u32);
                let mut s = self.lock();
                s.busy = false;
                s.next_try = started + WEATHER_RETRY_SEC;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// 日本時間
    const JST: i64 = 9 * 3600;

    /// 11/29 0 時から 48 時間の予報。wet(i) が Some((コード, 降水確率)) の時間は降る
    fn sample(wet: impl Fn(usize) -> Option<(i64, f64)>) -> Value {
        let start = NaiveDate::from_ymd_opt(2026, 11, 29).unwrap().and_hms_opt(0, 0, 0).unwrap();
        let hours: Vec<usize> = (0..48).collect();
        let (code, rain): (Vec<i64>, Vec<f64>) = hours.iter().map(|&i| wet(i).unwrap_or((1, 10.0))).unzip();
        json!({
            "utc_offset_seconds": JST,
            "current": {"time": "2026-11-29T15:15", "temperature_2m": 11.4, "apparent_temperature": 8.7, "weather_code": 1},
            "hourly": {
                "time": hours.iter().map(|&i| (start + Span::hours(i as i64)).format(HOUR_FORMAT).to_string()).collect::<Vec<_>>(),
                "weather_code": code,
                "temperature_2m": hours.iter().map(|&i| 12.0 - (i % 24) as f64 * 0.25).collect::<Vec<_>>(),
                "precipitation_probability": rain
            },
            "daily": {
                "time": ["2026-11-29", "2026-11-30"],
                "weather_code": [2, 61],
                "temperature_2m_max": [11.6, 15.2],
                "temperature_2m_min": [7.3, 5.0],
                "apparent_temperature_max": [8.9, 13.7],
                "apparent_temperature_min": [4.4, 2.9]
            }
        })
    }

    /// その地点（日本時間）の 11/d h:m の UNIX 秒
    fn at(d: u32, h: u32, m: u32) -> f64 {
        (NaiveDate::from_ymd_opt(2026, 11, d).unwrap().and_hms_opt(h, m, 0).unwrap() - Span::seconds(JST)).and_utc().timestamp() as f64
    }

    #[test]
    fn daytime_note_covers_the_next_hours_the_rest_of_today_and_tomorrow() {
        // 明日の 9〜15 時（33〜38）に雨
        let f = parse_forecast(&sample(|i| (33..39).contains(&i).then_some((61, 80.0))));
        let n = format_note(&f, "大阪", at(29, 15, 20));
        assert!(n.starts_with("# 天気（大阪）\n今（15時）は晴れ・11℃（体感9℃）。この先は、16時は晴れ・8℃（降水確率10%）、17時は晴れ・8℃（降水確率10%）。\n"), "{n}");
        assert!(n.contains("今日のこの後（〜24時）: 雨や雪の心配はなさそう（降水確率は最大10%）。このあと最低6℃。"), "{n}");
        assert!(n.contains("明日（11/30）: 小雨・最高15℃・最低5℃（体感は3〜14℃）。雨は9〜15時ごろ（降水確率は最大80%）。"), "{n}");
        assert!(n.contains("「今の天気」と聞かれたら、今からこの先 2 時間") && !n.contains("夜中"), "{n}");
    }

    #[test]
    fn at_night_tomorrow_means_after_sleeping() {
        // 夜中 3:30 の「明日」は、寝て起きたあとの 11/29。その日の 10〜12 時（10・11）に雪
        let f = parse_forecast(&sample(|i| (10..12).contains(&i).then_some((73, 70.0))));
        let n = format_note(&f, "", at(29, 3, 30));
        assert!(n.contains("明日（11/29。寝て起きたあと）: 晴れ時々くもり・最高12℃・最低7℃（体感は4〜9℃）。雪は10〜12時ごろ（降水確率は最大70%）。"), "{n}");
        assert!(n.contains("今は夜中なので、天気の話の「明日」は寝て起きたあとの11/29のこと（天気を「今日」と聞かれたときも、ふつうは同じ11/29のこと）。"), "{n}");
        assert!(n.contains("今（3時）は晴れ・11℃。この先は、4時"), "観測（15:15）が離れているので、3 時の予報を使う: {n}");
        assert!(!n.contains("今日のこの後") && !n.contains("11/30"), "{n}");
        // 5 時を過ぎたら、明日は暦の翌日
        assert!(format_note(&f, "", at(29, 5, 0)).contains("明日（11/30）"));
    }

    #[test]
    fn late_evening_next_hours_cross_midnight() {
        let f = parse_forecast(&sample(|i| (i == 23).then_some((61, 60.0))));
        let n = format_note(&f, "", at(29, 22, 10));
        assert!(n.contains("この先は、23時は小雨・6℃（降水確率60%）、0時は晴れ・12℃（降水確率10%）。"), "{n}");
        assert!(n.contains("今日のこの後（〜24時）: 雨は23時台（降水確率は最大60%）。"), "{n}");
        let f = parse_forecast(&sample(|i| (22..24).contains(&i).then_some((61, 60.0))));
        assert!(format_note(&f, "", at(29, 21, 10)).contains("雨は22〜24時ごろ"), "日の終わりは 24 時");
    }

    #[test]
    fn wet_hours_are_split_into_runs_and_sleeping_hours_are_ignored() {
        // 明日の 2 時（寝ている）・9〜10 時・15 時に雨、17 時に雪
        let f = parse_forecast(&sample(|i| match i {
            26 | 33 | 34 | 39 => Some((61, 70.0)),
            41 => Some((71, 60.0)),
            _ => None,
        }));
        let n = format_note(&f, "", at(29, 15, 20));
        assert!(n.contains("雨や雪は9〜11時ごろと15時台と17時台（降水確率は最大70%）。"), "{n}");
        assert!(!n.contains("2時台"), "寝ている時間の雨は見ない: {n}");
    }

    #[test]
    fn no_data_is_not_called_dry_and_odd_offsets_do_not_panic() {
        let start = NaiveDate::from_ymd_opt(2026, 11, 29).unwrap().and_hms_opt(0, 0, 0).unwrap();
        let times: Vec<String> = (0..48).map(|i| (start + Span::hours(i)).format(HOUR_FORMAT).to_string()).collect();
        let f = parse_forecast(&json!({"utc_offset_seconds": JST, "hourly": {"time": times, "temperature_2m": vec![10.0; 48]}}));
        let n = format_note(&f, "", at(29, 15, 20));
        assert!(!n.contains("心配はなさそう"), "降水確率も天気も無いのに言い切らない: {n}");
        assert!(n.contains("今日のこの後（〜24時）: このあと最低10℃。"), "{n}");
        let odd = parse_forecast(&json!({"utc_offset_seconds": i64::MAX, "daily": {"time": ["2026-11-30"], "temperature_2m_max": [20.0]}}));
        assert!(odd.utc_offset_sec.abs() <= MAX_UTC_OFFSET_SEC, "読み違いの時差は使わない");
        format_note(&Forecast { utc_offset_sec: i64::MAX, ..odd }, "", at(29, 12, 0));
    }

    #[test]
    fn missing_fields_are_left_out() {
        assert_eq!(format_note(&parse_forecast(&json!({"utc_offset_seconds": JST})), "大阪", at(29, 12, 0)), "", "言うことが無い");
        let f = parse_forecast(&json!({"utc_offset_seconds": JST, "current": {"weather_code": 999}, "daily": {"time": ["2026-11-30"], "temperature_2m_max": [20.0]}}));
        let n = format_note(&f, "", at(29, 12, 0));
        assert!(n.starts_with("# 天気\n明日（11/30）: 最高20℃。\n"), "{n}");
        assert_eq!((deg(12.5), deg(13.5), deg(-0.4)), ("12℃".into(), "14℃".into(), "0℃".into()), "Python の round と同じ");
    }

    #[test]
    fn coordinates_are_rounded() {
        assert_eq!(round_coord(34.693_74), 34.69);
        assert_eq!(round_coord(135.502_2), 135.5);
    }

    #[test]
    fn refreshes_on_schedule_retries_after_failure_and_drops_stale_notes() {
        let calls = Arc::new(AtomicUsize::new(0));
        let fail = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let (c, f) = (calls.clone(), fail.clone());
        let fetch: Arc<Fetch> = Arc::new(move |_, _| {
            c.fetch_add(1, Ordering::SeqCst);
            if f.load(Ordering::SeqCst) { anyhow::bail!("通信できない") } else { Ok(parse_forecast(&sample(|_| None))) }
        });
        let w = WeatherSource::with_fetch(34.69, 135.5, "", fetch, false);
        let t0 = at(29, 12, 0);
        assert!(w.note(t0).contains("今（12時）は晴れ"));
        assert!(w.note(t0 + 60.0).contains("今（12時）は晴れ"));
        assert_eq!(calls.load(Ordering::SeqCst), 1, "30 分たつまで取り直さない");
        fail.store(true, Ordering::SeqCst);
        let t1 = t0 + WEATHER_REFRESH_SEC;
        assert!(w.note(t1).contains("晴れ"), "取れなくても、古すぎなければ前の予報を使う");
        assert!(w.note(t1 + 60.0).contains("晴れ"));
        assert_eq!(calls.load(Ordering::SeqCst), 2, "失敗のあとは 5 分空ける");
        w.note(t1 + WEATHER_RETRY_SEC);
        assert_eq!(calls.load(Ordering::SeqCst), 3);
        assert_eq!(w.note(t0 + WEATHER_STALE_SEC), "", "古すぎる予報は添えない");
    }
}
