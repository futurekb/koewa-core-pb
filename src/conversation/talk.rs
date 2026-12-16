//! 会話の制御（koewa-suite の voice_suite/engine/conversation_turns.py の、v1 で使う流れ）。
//! マイクとスピーカーはこのスレッドが持つ（cpal のストリームは作ったスレッドから動かせない）。
//!
//! 1 ブロック（32 ms）ごとに: 区切り器 → 割り込みの判定 → ターンの状態機械。
//! 読み上げ中（渡し終えてから echo_tail_sec まで含む）は、スピーカーの回り込みで止まらないよう、割り込みのしきい値を上げる:
//! 「開始のしきい値」と「直近の読み上げ中のマイクの音量の 90 パーセンタイル」の大きい方 + echo_margin_db。
//! それでも割り込みと判定した声が、読み上げていた文をなぞっていたら（sounds_like_reply）、自分の声として捨てる。
//! - 話している最中: 途中の文字起こし（とその文での先読み）。間に入ったら確定用の文字起こし。
//! - 確定: 幻覚の判定 → 返答を頼む（最後まで受ける）→ かたまりに分けて先に lookahead 個を合成 → 順に鳴らす。
//!   speak_first_sentence（llama-server）なら、最初の文を書いたところで止めさせて合成し、鳴らし始めてから続きを書かせる
//!   （生成と合成は同時にしない。最初の音が、返答を書き終えるのを待たない）。
//! - 返事が聞こえる前に話した: 返答を捨てて言い足しを待つ。読み上げ中に話した: 止めて、聞こえたところまでを履歴に残す
//!   （次の依頼の直前に「途中でやめた」と 1 回だけ伝える。koewa-suite の mark_interrupted）。
//!
//! 往復は DB（storage）に保存し、始めるときにその声の人格・覚えていること・直近の往復を読み込む（続きから話す）。
//! 記憶の整理（llm::memory）: まだ整理していない往復が 4 往復たまったら、同じ LLM に記録係を頼む。
//! - 自分で起動した llama-server なら、記憶の枠（別の LlmWorker）で、相手が話している間も並べて走らせる（人が聞きながら整理するように）。
//!   返答を作る・読み上げる間は止め（同時だと返答の生成が 22.5 → 15.1 トークン/秒に落ちた。読み上げの合成とは同時に生成しない）、
//!   書いた所から続きを書かせる。
//! - そうでなければ（Ollama・使い回した llama-server）、相手も AI も黙っている間だけ走らせ、相手が話し始めたら取り消す。
//!
//! 覚えたことはプロンプトの頭の方に入るので、書き換えると依頼の読んだ所を使い回せなくなる。そこで、書き換えた記憶を
//! プロンプトに入れるのは、相手も AI も黙っていて返答も無いときまで待ち（相手が話している間に整理が終わっても、その返答は
//! 前の記憶のまま）、入れたらすぐ会話の依頼を先読みし直す（koewa-core だけ。整理の 3 秒後に話しかけたら、1,401 トークンを
//! 読み直して最初の音まで 6.9 秒かかった）。
//! 保存に失敗しても会話は続ける（ログと画面に出す）。
//!
//! 相づち（turn::backchannel）: 相手のターンの中の間ごとに、鳴らすかを決める。音は始めてから、誰も話さず返答も先読みも無いときに
//! 1 つずつ合成しておく（GPU のスレッドを文字起こし・返答の合成のために空けておく）。相手が話している間は合成しない。
//! 相づちの音は「AI が話している」に数えない（割り込み・回り込みの窓・言い足しの判定は返答の音だけで見る）。返答が無く、何も鳴っていないときだけ鳴らす。
//! 確定したら・相手が話し続けたら止める。スピーカーのときは、鳴っている間（と余韻の間）は回り込みのしきい値を超えた声だけを声と数える。
//!
//! 移していないもの: 重なりの柔らかい割り込み、回り込みで止めた返答の話し直し。
//! 回り込みの音量の追い方は koewa-suite に無い（koewa-suite はふだんヘッドホンで使う）。

use super::gpu::{ClipSpec, FailedJob, GpuEvent, GpuJob, GpuWorker, SttKind};
use super::llm::{GleanOut, LlmEvent, LlmJob, LlmWorker, Tokens};
use crate::llm::persona_guard::{check_style, correction_note, fix_first_person, good_example};
use super::text::{MAX_REPLY_CHARS, UNSPLIT_MAX_CHARS, calm_exclamations, is_single_sentence, clean_reply, sounds_like_reply, starts_generic, thin_ellipses, without_generic_opener};
use crate::audio::aec::{EchoFilter, delay_of};
use crate::audio::input::MicStream;
use crate::audio::level;
use crate::audio::output::{Player, Volume};
use crate::config::{AecMode, BackchannelMode, Config, LlmBackend, Retrieval, VoiceprintMode};
use crate::llm::chat::{CHAT_REPEAT_PENALTY, ChatBackend, Message, Role};
use crate::llm::llama_server::{DEFAULT_LOAD_TIMEOUT, LlamaServer, LlamaServerSettings};
use crate::llm::forgetting::{fact_intensity, period_of};
use crate::llm::memory::{Applied, EXTRACT_EVERY, GleanRequest, MemoryState, Turn, apply_checked_glean, approved_by_check, batch, check_messages, doubtful, glean_request, parse_json_object};
use crate::llm::ollama::OllamaClient;
use crate::llm::body::{NeedKind, NeedsPacer, body_note, current_needs};
use crate::llm::own_day::day_key as own_day_key;
use crate::llm::psyche::{Event, Psyche, detect_events, positive_reaction, reflect_messages, starts_laugh, without_laugh_opener};
use crate::llm::timeline::{conversation_bounds, local_time, timeline_notes, window_with_break};
use crate::llm::weather::WeatherSource;
use crate::llm::chat::PrefillStats;
use crate::llm::concepts::{CONCEPT_BATCH_TURNS, KNOWN_SHOWN_MAX, KnownConcept, concepts_messages, parse_concepts, turn_is_readable};
use crate::llm::prompt::{LocalTime, Memory, Profile, PromptOptions, Recalled, build_prefix, build_tail_with, history_window, is_stage_mark, opener_note};
use crate::recall::{Recall, RecallConfig};
use crate::storage::hearing::{mentions_unclear, overlaps};
use crate::storage::{Learned, Store, now_secs, voice_key};
use crate::stt::hallucination::{hotword_echo_reason, reject_reason, strip_trailing_junk};
use crate::stt::hotwords::{LEARNED_MAX, build_hotwords, split as split_hotwords, with_learned};
use crate::stt::uncertain::{UNCERTAIN_TOKEN_PROB, Uncertain, correction};
use crate::llm::mirror::{slip_note, vocabulary_note};
use crate::storage::vocabulary::Vocabulary;
use crate::turn::backchannel::{BackchannelConfig, BackchannelDecision, BackchannelInput, BackchannelKind, BackchannelPolicy, PHRASES};
use crate::turn::barge::BargeInDetector;
use crate::speaker::VoiceCheck;
use crate::speaker::voiceprint::FILE_NAME as VOICEPRINT_FILE;
use crate::llm::marks::{EmotionMark, effect as emotion_effect, emotion_at, extract_marks};
use crate::turn::chunking::{CHUNK_MAX_CHARS, PlannedChunk, plan_known_text_chunks};
use crate::turn::endpoint::Completeness;
use crate::turn::manager::{Action, Block, Decision, DecisionKind, Transcript, TurnConfig, TurnManager, TurnState};
use crate::turn::prosody::{Piece, VoiceCues, analyze};
use crate::turn::segmenter::{SegmenterConfig, SpeechSegmenter};
use anyhow::{Result, bail};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

/// マイクを待つ長さ（この間隔で状態を見回る）
/// 区間ごとの（音, 直前の区間からの録音されていない秒）
type VoicePieces = Vec<(Vec<f32>, f64)>;
/// 区間の印を覚えておく数の上限
const PIECE_MARKS_MAX: usize = 64;
const MIC_POLL: Duration = Duration::from_millis(20);
/// 読み込みを待つ間に、止める印を見る間隔
const LOAD_POLL: Duration = Duration::from_millis(100);
/// 再生のクリップの ID = 生成 × これ + かたまりの番号
const CHUNK_ID_BASE: u64 = 10_000;
// 履歴の印（言い終わらないうちに遮られた返答の末尾。話し方の実例から外すのに psyche と共有する）
use crate::llm::psyche::CUT_MARK;
/// 記憶の整理が失敗したら、これだけ待ってからやり直す（失敗が続くときに、整理を頼み続けて GPU を塞がないため）
const GLEAN_RETRY_SEC: f64 = 60.0;
/// 記憶の確認が何回止められたら、確かめずに当てはめるか
const CHECK_STOPS_MAX: usize = 5;
/// 先読みした前置き（システムプロンプト・履歴・安定の注）を、返答の依頼にそのまま使う上限（秒）。
/// これより古いと、天気・体の感じ・時間の流れの言い方が古くなるので作り直す
const PREFIX_MAX_AGE_SEC: f64 = 600.0;
/// 返答が終わったあと、次の依頼の前置きを先読みさせてよいか確かめる間隔（秒）
const PREFETCH_CHECK_SEC: f64 = 1.0;
/// 気持ちの振り返りを止められてよい回数（相手が話し続けると、毎回止まる）
const REFLECT_ATTEMPTS_MAX: usize = 5;
/// 概念の取り出しを止められてよい回数（超えたら、その往復はあとで初めから）
const CONCEPT_ATTEMPTS_MAX: usize = 5;
/// まだ概念を取り出していない往復がこれだけ溜まったら取り出す（1 往復ずつ頼むと、知っている概念の一覧を毎回読ませることになる）
const CONCEPT_BATCH_MIN: usize = 4;
/// 取り出す往復があるかを DB に見に行く間隔（秒）
const CONCEPT_CHECK_SEC: f64 = 5.0;
/// 心の状態が読めなかったときのバックアップの理由
const PSYCHE_BACKUP_REASON: &str = "psyche-unreadable";
/// 時間の流れの注のために持つ往復の日時の数（今回の会話の始まりを探せればよい）
const EXCHANGE_TIMES_KEPT: usize = 200;
/// 言いかけのまま確定した（考えて止まった）ときに LLM へ伝える注
const PAUSED_NOTE: &str = "相手は言いかけのところで止まっています。考えている途中かもしれません。内容に答えたり話を広げたりせず、「うん、それで？」のような短い一言で続きを促してください。（このような説明や括弧書きを返答に書かないこと）";
/// 遮られた返答の、次の依頼に伝える末尾の長さ
const HEARD_TAIL_CHARS: usize = 40;
/// 回り込みの音量を見る窓（ブロックの数。約 1.5 秒）
const ECHO_WINDOW_BLOCKS: usize = 47;
/// 窓にこれだけ溜まるまでは割り込みを受け付けない（読み上げの始まりの回り込みの大きさが分からないため）
const ECHO_MIN_BLOCKS: usize = 15;
/// 回り込みの音量とみなすパーセンタイル
const ECHO_PERCENTILE: f64 = 90.0;
/// スピーカーで、回り込みの遅延をまだ推定していないときに、鳴らし始めてから回り込みが届くまでとみなす秒（Soundcore 3 で 0.32〜0.36 秒だった）
const ECHO_ONSET_DEFAULT_SEC: f64 = 0.4;
/// 回り込みの照合に使う、鳴らし始めていた最後のかたまりの数（koewa-suite の ECHO_RECENT_CHUNKS）
const ECHO_RECENT_CHUNKS: usize = 2;
/// 返答が鳴り終わってから（余韻のあと）これだけの間に始まったターンも、回り込みかを照合する
const ECHO_CHECK_AFTER_SEC: f64 = 1.0;
/// 鳴り終えて（回り込みの余韻も過ぎて）からこれだけ経って始まったターンだけを声紋に足す
const ENROLL_QUIET_SEC: f64 = 1.0;
/// 記憶をプロンプトに入れるのは、静かな状態がこれだけ続いてから。入れると全体を読み直す（約 6 秒）ので、
/// 鳴り終わってすぐ入れると、相手の次の発言がその後ろで待たされた（2026-11-29 の会話で 6.8 秒）
const APPLY_QUIET_SEC: f64 = 10.0;
/// 前置きに入る記憶（あらすじ・基本情報）は、静かな状態がこれだけ続くまで待たせる。
/// 10 秒で入れると、読み直しの約 7 秒の間に相手が話し始め、最初の音まで 7.6 秒かかった（2026-12-05 の会話）
const HEAD_APPLY_QUIET_SEC: f64 = 90.0;
/// 相づちの音の再生の ID（返答のかたまりの ID と重ならない）
const BACKCHANNEL_CLIP_ID: u64 = u64::MAX;
/// かたまりの間の無音のクリップの ID（返答のかたまりには数えないので、生成の ID の範囲の外に置く）
const SILENCE_CLIP_ID: u64 = u64::MAX - 1;
/// 相づちの音の作り方（koewa-suite の TALK_BACKCHANNEL_SPEED 1.4・TALK_BACKCHANNEL_MAX_MS 700・BACKCHANNEL_MAX_FIT 1.3）
const BACKCHANNEL_CLIP: ClipSpec = ClipSpec { speed: 1.4, max_sec: 0.7, max_fit: 1.3 };
/// 相づちの音量（koewa-suite の TALK_BACKCHANNEL_GAIN）
const BACKCHANNEL_GAIN: f32 = 0.8;
/// 出力の名前にこれが入っていればヘッドホンとみなす（小文字にして比べる）
const HEADPHONE_WORDS: &[&str] = &["ヘッドホン", "ヘッドフォン", "ヘッドセット", "イヤホン", "headphone", "headset", "earphone", "earbud"];
/// ログに出す、相手の発言の末尾の文字数
const BACKCHANNEL_LOG_CHARS: usize = 16;

/// 画面・CLI に知らせる出来事
#[derive(Debug, Clone)]
pub enum TalkEvent {
    /// 準備ができた（GPU の使用量）
    Ready { gpu_mib: Option<usize> },
    State(TurnState),
    /// 相手の発言（確定した文字起こし）
    User(String),
    /// 文字起こしを捨てた（理由）
    Dropped { text: String, reason: String },
    /// AI の返答（全文）
    Reply(String),
    /// 読み上げを遮られた（聞こえたところまで）
    Interrupted { heard: String },
    /// 1 ターンの時間の内訳
    Timing(String),
    /// 知らせること（読み込んだ履歴など）
    Info(String),
    /// 続けられるエラー
    Warning(String),
}

/// 1 ターンの時刻（会話の始まりからの秒）
#[derive(Debug, Clone, Default)]
struct Marks {
    speech_end: f64,
    commit: f64,
    stt_done: f64,
    llm_first: Option<f64>,
    llm_done: f64,
    first_tts: f64,
    first_audio: f64,
    tokens: Tokens,
    /// 最初の依頼（最初の文で止めたときは、その依頼）で読んだ量と使い回した量
    first: Tokens,
}

/// いま作っている（鳴らしている）返答
struct Reply {
    generation: u64,
    user_text: String,
    /// 相手の発言で、文字起こしがあいまいだった語（保存して、記憶で強めない）
    unsure: Vec<Uncertain>,
    text: String,
    chunks: Vec<PlannedChunk>,
    /// 返答に付いていた感情の印（剥がしたあとの文での文字位置。psyche の mood とは別）
    emotion_marks: Vec<EmotionMark>,
    /// 合成を頼んだかたまりの数
    sent: usize,
    /// 再生に積んだかたまりの数
    enqueued: usize,
    /// 鳴らし終えた（デバイスに渡し終えた）かたまりの数
    finished: usize,
    /// 履歴に入れた
    in_history: bool,
    /// この返答の依頼に使った「途中でやめた」の注（返答を捨てたら戻す）
    note: Option<String>,
    /// 保存した往復の id
    exchange: Option<i64>,
    marks: Marks,
    /// 依頼のメッセージ（最初の文のあとで続きを書かせるときに使う）
    messages: Vec<Message>,
    /// 最初の文（LLM が書いたまま。続きの依頼に AI の発言として置く）。最初の文で止めていなければ None
    raw_head: Option<String>,
    /// 最初の文のかたまりの数（これを合成し終えたら続きを頼む）
    head_chunks: usize,
    /// 続きを頼んだ
    continue_sent: bool,
    /// 返答を書き終えた（ここまでは、かたまりを鳴らし終えても返答を終えない）
    complete: bool,
    /// 一人称を直した数（最初の文と続きの合計）
    fixed: usize,
    /// 2 文以上か、分けて合成する返答: 一部だけ調子が上がるので、読み上げでは「！」を「。」にする
    calm: bool,
    /// 物音で止めた返答の言い直しなら、読み始めるかたまりの番号（LLM を使わない。時間のログは出さない）。
    /// かたまりは全文のまま持ち、手前は鳴らし終えたものとして数える（遮られたときの「聞こえた所」と感情の印の位置が全文で合う）
    resumed: Option<usize>,
}

impl Reply {
    /// 合成に渡す文
    fn spoken(&self, index: usize) -> String {
        if self.calm { calm_exclamations(&self.chunks[index].text) } else { self.chunks[index].text.clone() }
    }

    /// かたまり index の文頭の文字位置（感情の印の範囲と照らす。かたまりの文字数の累積で近似する）
    fn chunk_start(&self, index: usize) -> usize {
        self.chunks[..index].iter().map(|c| c.text.chars().count()).sum()
    }
}

/// かたまりの並びを 1 つの文に戻す（回り込みの照合用）
fn chunks_text(chunks: &[PlannedChunk]) -> String {
    chunks.iter().map(|c| c.text.as_str()).collect()
}

/// かたまり index の合成の話速（感情の印の反映。pause_emotion が切なら 1）
fn chunk_duration_scale(cfg: &Config, r: &Reply, index: usize) -> f64 {
    if !cfg.talk.pause_emotion {
        return 1.0;
    }
    emotion_effect(emotion_at(&r.emotion_marks, r.chunk_start(index))).duration_scale
}

/// かたまり index のあとに置く間（ms。最後のかたまり・pause_emotion が切なら 0）
fn chunk_pause_ms(cfg: &Config, r: &Reply, index: usize) -> u32 {
    if !cfg.talk.pause_emotion || index + 1 >= r.chunks.len() {
        return 0;
    }
    let scale = emotion_effect(emotion_at(&r.emotion_marks, r.chunk_start(index))).pause_scale;
    r.chunks[index].pause_ms(&cfg.talk.pause_config(), scale)
}

/// 往復の保存（失敗しても会話は続ける。ログに出す）
struct Journal {
    store: Store,
    voice: String,
    /// まだ整理していない往復の数
    unmemorized: usize,
    /// いまの返答の依頼の相手の発言と、話に関係して思い出した facts（その発言の往復を保存したときに強める。#105 Stage 3）
    recalled_facts: Option<(String, Vec<String>)>,
    /// 前に保存した往復と、その発言であいまいだった語（次の発言で、聞き返しへの訂正を拾う）
    last_unsure: Option<(i64, Vec<String>)>,
    /// last_unsure の 1 つ前（いまの往復を取り消したときに戻す）
    before_last: Option<(i64, Vec<String>)>,
    /// 聞き違いとして扱う語と、読んだ時刻
    misheard_cache: Option<(f64, Vec<String>)>,
    /// 話し方に回す語彙（相手の呼び方・口癖・聞き違い。#105 Stage 4）。訂正を拾ったときと、概念を取り出したときに読み直す
    vocab: Vocabulary,
}

/// 聞き違いとして扱う語を使い回す長さ（秒）
const MISHEARD_CACHE_SEC: f64 = 60.0;

/// 頼んでいる記憶の整理
struct Glean {
    req: GleanRequest,
    /// 整理する往復（済んだら、同じ往復で気持ちを振り返る）
    turns: Vec<Turn>,
    /// 頼んだときの記憶（答えはこれに当てはめる）
    state: MemoryState,
    /// 整理する往復の id
    ids: Vec<i64>,
    /// 書いた所（止めたら、ここから続きを書かせる）
    partial: String,
    /// 頼んでいる（答えを待っている）
    running: bool,
    /// 止めるよう頼んだ
    pausing: bool,
    /// 止めた回数
    pauses: usize,
    /// 整理の答えのうち、落ちかけた候補の確認待ち（あれば、次に頼むのは確認）
    check: Option<Check>,
    /// 頼み始めたときの履歴のメッセージ数（整理した往復がいつ履歴の窓から出るかの目安）
    history_len: usize,
}

/// 落ちかけた候補の確認
struct Check {
    result: serde_json::Map<String, serde_json::Value>,
    candidates: Vec<String>,
    messages: Vec<Message>,
    /// 止められた回数
    stopped: usize,
}

impl Journal {
    /// 往復を保存する。unsure は相手の発言で文字起こしがあいまいだった語（記憶で強めない。聞き返しの訂正を拾うのにも使う）
    fn add(&mut self, user: &str, reply: &str, unsure: &[Uncertain]) -> Option<i64> {
        let now = now_secs();
        let id = self.store.add_exchange(&self.voice, user, reply, now).map_err(|e| tracing::warn!("往復を保存できない: {e:#}")).ok();
        self.unmemorized += usize::from(id.is_some());
        if let Some(id) = id
            && let Err(e) = self.store.add_unsure(id, unsure)
        {
            tracing::warn!("あいまいだった語を残せない: {e:#}");
        }
        self.check_correction(user, unsure, now);
        let latest = id.map(|i| (i, unsure.iter().map(|u| u.word.clone()).collect()));
        self.before_last = std::mem::replace(&mut self.last_unsure, latest);
        // 別の依頼（割り込みのあとの新しい発言）の分では強めない。保存できなかった往復でも強めない
        let mut recalled = match self.recalled_facts.take() {
            Some((said, facts)) if said == user && id.is_some() => facts,
            other => {
                self.recalled_facts = other;
                Vec::new()
            }
        };
        // あいまいに聞こえた語・訂正された聞き違いを含む記憶は強めない（聞き違いが続いても強まらない）
        let mut blocked: Vec<String> = unsure.iter().map(|u| u.word.clone()).collect();
        if !recalled.is_empty() {
            blocked.extend(self.misheard(now));
        }
        let before = recalled.len();
        recalled.retain(|f| !mentions_unclear(f, &blocked));
        if recalled.len() < before {
            tracing::info!("聞き違いかもしれない語を含むので、{} 件は強めない", before - recalled.len());
        }
        match self.store.rehearse_facts(&self.voice, &recalled, now) {
            Ok(n) if n > 0 => tracing::info!("話に出た記憶を {n} 件強めた"),
            Ok(_) => {}
            Err(e) => tracing::warn!("話に出た記憶を強められない: {e:#}"),
        }
        id
    }

    /// 心の状態を保存する（失敗しても会話は続ける。ログに出す）
    fn save_psyche(&self, p: &Psyche) {
        let saved = serde_json::to_string(p).map_err(anyhow::Error::from).and_then(|s| self.store.save_psyche(&self.voice, &s, now_secs()));
        if let Err(e) = saved {
            tracing::warn!("心の状態を保存できない: {e:#}");
        }
    }

    fn update(&self, id: Option<i64>, reply: &str, interrupted: bool) {
        if let Some(id) = id
            && let Err(e) = self.store.update_reply(id, reply, interrupted)
        {
            tracing::warn!("保存した返答を書き換えられない: {e:#}");
        }
    }

    /// 前の発言であいまいだった語を AI が聞き返し、相手が否定したら、聞き違いとして記録する
    fn check_correction(&mut self, user: &str, unsure: &[Uncertain], now: f64) {
        let Some((prev, words)) = self.last_unsure.as_ref().filter(|(_, w)| !w.is_empty()) else { return };
        let reply = match self.store.exchanges_by_ids(&[*prev]) {
            Ok(mut rows) => rows.pop().map(|x| x.reply).unwrap_or_default(),
            Err(e) => {
                tracing::warn!("前の往復を読めない: {e:#}");
                return;
            }
        };
        let Some((wrong, mut right)) = correction(words, &reply, user) else { return };
        // 言い直しもあいまいに聞こえたなら、言い直しは覚えない（文字起こしの語彙に入るので、聞き違いを教わらない）
        if unsure.iter().any(|u| crate::storage::hearing::overlaps(&right, &u.word)) {
            tracing::info!("言い直しもあいまいだったので、言い直しの語は覚えない");
            right.clear();
        }
        self.misheard_cache = None;
        match self.store.record_misheard(&self.voice, &wrong, &right, Some(*prev), now) {
            Ok(()) => tracing::info!("聞き違いを訂正された: 「{wrong}」{}（概念にせず、記憶も強めない）", if right.is_empty() { String::new() } else { format!("→「{right}」") }),
            Err(e) => tracing::warn!("聞き違いを記録できない: {e:#}"),
        }
        self.refresh_vocab();
    }

    /// 話し方に回す語彙を読み直す（読めなければ前のまま）
    fn refresh_vocab(&mut self) {
        match self.store.vocabulary(&self.voice) {
            Ok(v) => self.vocab = v,
            Err(e) => tracing::warn!("覚えた語彙を読めない: {e:#}"),
        }
    }

    /// いま聞き違いとして扱う語（会話のスレッドで毎回 DB を探さないよう、MISHEARD_CACHE_SEC だけ使い回す）
    fn misheard(&mut self, now: f64) -> Vec<String> {
        if let Some((at, words)) = &self.misheard_cache
            && now - at < MISHEARD_CACHE_SEC
        {
            return words.clone();
        }
        let words = self.store.misheard_words(&self.voice).unwrap_or_else(|e| {
            tracing::warn!("聞き違いの記録を読めない: {e:#}");
            Vec::new()
        });
        self.misheard_cache = Some((now, words.clone()));
        words
    }

    fn delete(&mut self, id: Option<i64>) {
        let Some(id) = id else { return };
        // 取り消した往復の分は、前の発言の訂正を拾う機会に戻す
        if self.last_unsure.as_ref().is_some_and(|(i, _)| *i == id) {
            self.last_unsure = self.before_last.take();
        }
        match self.store.delete_exchange(id) {
            Ok(()) => self.unmemorized = self.unmemorized.saturating_sub(1),
            Err(e) => tracing::warn!("保存した往復を消せない: {e:#}"),
        }
    }
}

/// 相づち
struct Backchannel {
    policy: BackchannelPolicy,
    /// 鳴らす（false なら記録だけ）
    plays: bool,
    /// 出力がヘッドホン（音がマイクに回り込まない）
    headphones: bool,
    /// 種類ごとの用意した音（音量を掛けたもの, レート, 言葉）
    clips: HashMap<BackchannelKind, Vec<(Vec<f32>, u32, String)>>,
    /// 種類ごとに、次に鳴らす番号（同じ種類が続いたら言い回しを替える）
    next: HashMap<BackchannelKind, usize>,
    /// まだ作っていない音（種類, 言葉）
    pending: Vec<(BackchannelKind, String)>,
    /// GPU のスレッドに 1 つ頼んでいる
    in_flight: bool,
    /// これより前は、鳴らした相づちがマイクに回り込みうる（スピーカーのとき。会話の始まりからの秒）
    guard_until: f64,
}

impl Backchannel {
    /// 設定と出力の名前から。切ってあれば None
    fn new(mode: BackchannelMode, speaker: &str) -> Option<Self> {
        let headphones = looks_like_headphones(speaker);
        let plays = match mode {
            BackchannelMode::Off => return None,
            BackchannelMode::On => true,
            BackchannelMode::Log => false,
            BackchannelMode::Auto => headphones,
        };
        let policy = BackchannelPolicy::new(BackchannelConfig::default());
        Some(Self { policy, plays, headphones, clips: HashMap::new(), next: HashMap::new(), pending: Vec::new(), in_flight: false, guard_until: f64::NEG_INFINITY })
    }

    /// その種類の音を、言い回しを順に替えて
    fn take_clip(&mut self, kind: BackchannelKind) -> Option<(Vec<f32>, u32, String)> {
        let items = self.clips.get(&kind).filter(|v| !v.is_empty())?;
        let n = self.next.entry(kind).or_insert(0);
        let clip = items[*n % items.len()].clone();
        *n += 1;
        Some(clip)
    }
}

/// 出力の名前がヘッドホンらしいか（Windows の名前は「ヘッドホン (機器の名前)」）
fn looks_like_headphones(name: &str) -> bool {
    let name = name.to_lowercase();
    HEADPHONE_WORDS.iter().any(|w| name.contains(w))
}

/// 保存から読み込んだもの
struct Saved {
    journal: Option<Journal>,
    profile: Profile,
    memory: Memory,
    history: Vec<Message>,
    /// 往復の日時（UNIX 秒、古い順）
    exchange_times: Vec<f64>,
    psyche: Psyche,
}

/// その声の人格・覚えていること・直近の往復を読み込む。読めなければ既定で始める（画面に知らせる）
fn load_saved(cfg: &Config, emit: &mut dyn FnMut(TalkEvent)) -> Saved {
    let voice = voice_key(&cfg.models.voice);
    let mut saved = Saved { journal: None, profile: cfg.profile.to_profile(), memory: Memory::default(), history: Vec::new(), exchange_times: Vec::new(), psyche: Psyche::default() };
    let path = cfg.db_path();
    if !cfg.storage.save_history && !path.is_file() {
        return saved;
    }
    let store = match Store::open(&path) {
        Ok(s) => s,
        Err(e) => {
            emit(TalkEvent::Warning(format!("会話の保存を開けないので、保存せずに話す: {e:#}")));
            return saved;
        }
    };
    let loaded = (|| -> Result<_> {
        let profile = store.profile(&voice)?;
        let memory = store.memory(&voice)?;
        let history = if cfg.storage.save_history { store.recent_history(&voice, cfg.memory.history_turns)? } else { Vec::new() };
        let times = if cfg.storage.save_history { store.recent_exchange_times(&voice, EXCHANGE_TIMES_KEPT)? } else { Vec::new() };
        Ok((profile, memory, history, times))
    })();
    match loaded {
        Ok((profile, memory, history, times)) => {
            saved.exchange_times = times;
            let imported = profile.is_some();
            saved.profile = cfg.profile.apply(profile.unwrap_or_default());
            emit(TalkEvent::Info(format!(
                "声「{voice}」: {}・覚えていること {} 件・前回までの往復 {} 件",
                if imported { "取り込んだ人格" } else { "設定ファイルの人格" },
                memory.facts.len() + memory.user_facts.len(),
                history.len() / 2
            )));
            saved.memory = memory;
            saved.history = history;
        }
        Err(e) => emit(TalkEvent::Warning(format!("保存した記憶を読めないので、既定で話す: {e:#}"))),
    }
    if cfg.storage.save_history {
        let unmemorized = store.count_pending(&voice).unwrap_or_else(|e| {
            tracing::warn!("まだ整理していない往復を数えられない: {e:#}");
            0
        });
        if cfg.talk.mood {
            saved.psyche = load_psyche(&store, &voice);
        }
        let mut j = Journal { store, voice, unmemorized, recalled_facts: None, last_unsure: None, before_last: None, misheard_cache: None, vocab: Vocabulary::default() };
        j.refresh_vocab();
        let v = &j.vocab;
        tracing::info!("覚えた語彙: 呼び方 {} 個・口癖 {} 個・言い直された聞き違い {} 個", v.terms.len(), v.phrases.len(), v.corrections.len());
        saved.journal = Some(j);
    }
    saved
}

/// 保存した心の状態。読めなければ（壊れていれば）、上書きする前にバックアップを残して初めから（1 日 1 回。起動のたびに増やさない）
fn load_psyche(store: &Store, voice: &str) -> Psyche {
    let text = match store.psyche(voice) {
        Ok(Some(t)) => t,
        Ok(None) => return Psyche::default(),
        Err(e) => {
            tracing::warn!("心の状態を読めないので、初めから: {e:#}");
            return Psyche::default();
        }
    };
    match serde_json::from_str::<Psyche>(&text) {
        Ok(p) => {
            tracing::info!("心の状態: {}", p.summary());
            p
        }
        Err(e) => {
            match store.backup_daily(PSYCHE_BACKUP_REASON) {
                Ok(Some(bak)) => tracing::warn!("心の状態が読めないので、初めから（元の DB は {} に残した）: {e}", bak.display()),
                Ok(None) => tracing::warn!("心の状態が読めないので、初めから（今日のバックアップはもうある）: {e}"),
                Err(b) => tracing::warn!("心の状態が読めないので、初めから（バックアップも作れなかった: {b:#}）: {e}"),
            }
            Psyche::default()
        }
    }
}

struct Ctx<'a> {
    cfg: &'a Config,
    /// 文字起こしに渡している語彙（書き写しの判定にも使う）
    hotwords: String,
    t0: Instant,
    mgr: TurnManager<Vec<f32>>,
    barge: BargeInDetector,
    /// 読み上げ中の割り込みを声紋で確かめる（[talk] voiceprint。確かめないときは None）
    voice_check: Option<VoiceCheck>,
    gpu: GpuWorker,
    llm: LlmWorker,
    player: Player,
    current: Arc<AtomicU64>,
    journal: Option<Journal>,
    /// 記憶の思い出し（意味の近さ。[memory] retrieval = "vector" のとき。#105）
    recall: Option<Recall>,
    profile: Profile,
    memory: Memory,
    prompt: PromptOptions,
    history: Vec<Message>,
    /// 往復の日時（UNIX 秒、古い順。時間の流れの注に使う）
    exchange_times: Vec<f64>,
    /// 体の感じを伝えた時刻（同じ種類を続けて伝えない）
    body_pacer: NeedsPacer,
    /// 心（気分・相手との距離。[talk] mood）
    psyche: Psyche,
    /// 天気（[weather]）。注は手元のものを使い、取り直しは裏でする
    weather: Option<WeatherSource>,
    /// いま作っている返答の依頼に添えた体の感じ（返答を鳴らし始めたら伝えたことにする）
    body_pending: Option<NeedKind>,
    /// 次の依頼の直前に 1 回だけ添える注（遮られたこと）
    note: Option<String>,
    /// 口調がずれた次の依頼に 1 回だけ添える注意（保存しない）
    style_note: Option<String>,
    reply: Option<Reply>,
    /// 頼んでいる文字起こし（ターン, 種類）
    stt_busy: Option<(u64, SttKind)>,
    /// 確定したが、まだ確定用の文字起こしを頼んでいないターン
    need_final: Option<u64>,
    /// 確定用の文字起こしの結果（ターン, 音声の時刻, 信頼度, 音声の秒数）。確定でそのまま使う
    decode_info: Option<(u64, f64, f64, f64)>,
    /// decode_info の文字起こしの、聞き取りがあいまいな語
    decode_unsure: Vec<Uncertain>,
    /// LLM が返答を作っている
    llm_busy: bool,
    marks: Marks,
    can_prefill: bool,
    /// 読み上げ中のマイクの音量（回り込みの大きさ）
    echo: VecDeque<f64>,
    /// 確定したターンの音（ターン, 区間ごとの音と、直前の区間からの録音されていない秒）。final_transcript で声の様子を測るのに使って消す。
    /// 文字数は確定した文字起こしで数えるため、確定のあとに測る
    voice_audio: Option<(u64, VoicePieces)>,
    /// 閉じた区間ごとの（閉じた時刻, 録音の長さ）。ターンの区間（の最後の n 個）と対応し、区間の間の実際の間を知るのに使う
    piece_marks: Vec<(f64, f64)>,
    /// ターンの音のサンプルレート
    voice_rate: u32,
    /// いつもの声の様子（[talk] voice_cues）
    voice_cues: VoiceCues,
    /// 直前の確定は、言いかけのまま hold_sec 待ったもの（final_transcript で使って消す）
    paused_commit: bool,
    /// 直前の発話にあいまいな語があったか（言い直しを見分けて、聞き返しの基準をゆるめる）
    last_unsure: Option<HeardUnsure>,
    /// 割り込みで止めた返答の続き（割り込んだ音が声でなかったら、止めた所から言い直す）
    resume: Option<Resume>,
    /// 今の読み上げを鳴らし始めた時刻（鳴っていなければ None）
    playing_since: Option<f64>,
    /// 鳴らし始めてから回り込みがマイクに届くまでの秒（回り込みの除去が推定した遅延。ヘッドホンなら 0）
    echo_onset: f64,
    /// これより前は、まだ鳴っているとみなす（会話の始まりからの秒）
    playing_until: f64,
    /// 遮った（鳴り終えた）返答の、鳴らし始めていた最後の文（回り込みの照合に使う）
    echo_source: String,
    /// これより前に始まったターンは、回り込みかを照合する
    echo_check_until: f64,
    /// 遮った返答の全文と、保存した往復の id（回り込みで遮ったと分かったら履歴を戻す）
    interrupted_full: Option<(String, Option<i64>)>,
    /// 始めたとき（と記憶を書き換えたとき）の先読みが終わっていない（終わるまで、話している間の先読みで取り消さない）
    warming: bool,
    /// 頼んでいる記憶の整理
    glean: Option<Glean>,
    /// 頼んでいる気持ちの振り返り
    reflection: Option<Reflection>,
    /// 頼んでいる概念の取り出し（[memory] associate）
    concept_job: Option<ConceptJob>,
    /// これより前は概念の取り出しを頼まない・DB を見に行かない（会話の始まりからの秒）
    concepts_after: f64,
    /// 自分の一日を書かせている（[talk] own_day）
    own_day_job: OwnDayJob,
    /// これより前は記憶の整理を頼まない（失敗したあと。会話の始まりからの秒）
    glean_retry_after: f64,
    /// 記憶の整理のスレッド（記憶の枠。無ければ会話のスレッドで、黙っている間だけ）
    memory_llm: Option<LlmWorker>,
    /// 途中の文字起こしの時間（ミリ秒の合計, 回数）。[整理していないとき, 整理と並べたとき]
    partial_stt: [(f64, usize); 2],
    /// 保存したが、まだプロンプトに入れていない記憶（と、名前が変わったときの人格）
    pending_memory: Option<(Memory, Option<Profile>)>,
    /// 記憶の適用を待っていて、静かになった時刻（会話の始まりからの秒）
    apply_quiet_since: Option<f64>,
    /// 前置きに入る記憶を待たせ始めたときの履歴のメッセージ数
    head_deadline: Option<usize>,
    /// 相づち（切ってあれば None）
    backchannel: Option<Backchannel>,
    /// 返答の最初の文で読み始める
    split_head: bool,
    /// 次の依頼の前置き（先読みしたもの。返答の依頼がそのまま使い回す）
    prefix: Option<PrefixSnapshot>,
    /// 前置きの番号の次（作るたびに増やす）
    next_prefix_id: u64,
    /// 記憶・人格を入れた回数（前置きが古くなる）
    prefix_epoch: u64,
    /// 頼んだ先読みで、まだ結果が来ていないもの（頼んだ順）
    prefills: VecDeque<PrefillJob>,
    /// 前置きの先読みを前に確かめた時刻（会話の始まりからの秒）
    prefetch_checked_at: f64,
}

/// 頼んだ先読み 1 つ
struct PrefillJob {
    /// 始めたとき・記憶を入れたときの先読み（終わるまで、返答の依頼で取り消さない）
    warm: bool,
    /// 読ませた前置きの番号
    prefix: u64,
}

/// 返答の依頼の前置き: [システムプロンプト, 履歴の窓, 安定の注]。1 往復のあいだ同じ文字列を使い回す（先読みと返答の依頼で、先頭のトークンが同じになる）。
/// 履歴・記憶・人格・自分の一日・天気のどれかが変わったか、PREFIX_MAX_AGE_SEC より古くなったら作り直す
struct PrefixSnapshot {
    id: u64,
    /// 作った時刻（UNIX 秒）
    built_at: f64,
    /// 作ったときの履歴・往復の日時・記憶を入れた回数・自分の一日の注・天気の注（変わったら作り直す）
    history: Vec<Message>,
    exchange_times: Vec<f64>,
    epoch: u64,
    head: String,
    weather: String,
    /// 安定の注に入れた内面の注（変わったら作り直す。[talk] mood が無ければ空）
    psyche_note: String,
    /// build_prefix に渡した履歴の窓（覚えていることを選ぶ手掛かり）
    recent: Vec<Message>,
    messages: Vec<Message>,
    /// 体の感じの注に入れたもの（返答の依頼で body_pending にする）と、ログ用の言い方・強さ
    body_picked: Option<(NeedKind, &'static str, f64)>,
    /// 安定の注の文字数
    stable_chars: usize,
    prefill_sent: bool,
    /// 先読みの結果（読み終えたら true・取り消し・失敗なら false。まだなら None）
    prefill_done: Option<bool>,
}

impl Ctx<'_> {
    fn now(&self) -> f64 {
        self.t0.elapsed().as_secs_f64()
    }
}

/// 会話を始めて、stop が立つかエラーになるまで続ける（読み込みの途中でも stop で抜ける）。
/// volume は AI の声（相づちも）の音量。会話の途中で変えてもよい
pub fn run(cfg: &Config, device: &str, stop: Arc<AtomicBool>, volume: Volume, emit: &mut dyn FnMut(TalkEvent)) -> Result<()> {
    // 重みが足りないときは、音声デバイスを開く前に全部まとめて知らせる
    cfg.check_model_files()?;
    // 同じ USB 機器のマイクとスピーカーを使うとき、マイクを先に開くとスピーカーが開けないことがある
    let player = Player::open_with(cfg.audio.speaker.as_deref(), volume, cfg.audio.limit_voice)?;
    let mut backchannel = Backchannel::new(cfg.talk.backchannel, &player.device_name);
    if let Some(b) = &backchannel {
        let how = if b.plays { "鳴らす" } else { "記録だけ（鳴らすなら [talk] backchannel = \"on\"）" };
        emit(TalkEvent::Info(format!("相づち: {how}・出力「{}」{}", player.device_name, if b.headphones { "はヘッドホン" } else { "" })));
    }
    let mut saved = load_saved(cfg, emit);
    let weather = weather_source(cfg, emit);
    let gen_lock = Arc::new(RwLock::new(()));
    let current = Arc::new(AtomicU64::new(0));
    // 重みの読み込み（GPU のスレッド）と LLM の準備を並べて進める
    // 上書きの書き方（「、」「,」「，」・空白区切り）は、Whisper に渡すときも書き写しの判定でも同じ「、」区切りにそろえる
    let hotwords = match &cfg.stt.hotwords {
        Some(h) => build_hotwords(&split_hotwords(h).iter().map(String::as_str).collect::<Vec<_>>()),
        None => {
            let p = &saved.profile;
            build_hotwords(&[p.ai_name.as_str(), p.user_call.as_str(), p.user_name.as_str()])
        }
    };
    let hotwords = add_learned_hotwords(cfg, saved.journal.as_ref(), hotwords);
    tracing::info!("文字起こしの語彙: 「{hotwords}」");
    let m = &cfg.memory;
    let outside = if m.retrieval == crate::config::Retrieval::Vector && m.recall_exchanges > 0 { "思い出しとあらすじで補う" } else { "あらすじだけで補う" };
    tracing::info!("短期記憶: 直近 {} 往復（超えたら {} 往復ずつまとめて縮める）。窓の外は{outside}", m.history_turns, m.history_step);
    let gpu = GpuWorker::spawn(cfg.models.clone(), device.to_string(), hotwords.clone(), gen_lock.clone(), current.clone())?;
    let (backend, _server, model, repeat_penalty, can_prefill): (Box<dyn ChatBackend>, Option<LlamaServer>, String, Option<f64>, bool) =
        match cfg.llm.backend {
            LlmBackend::Llama => {
                let s = LlamaServerSettings {
                    model: cfg.llm.model.clone(),
                    port: cfg.llm.port,
                    exe: cfg.llm.llama_server_exe.clone(),
                    cpu_moe_layers: cfg.llm.cpu_moe_layers,
                    memory_slot: remembers(cfg),
                    log_path: Some(std::env::temp_dir().join(format!("koewa-llama-server-{}.log", cfg.llm.port))),
                    ..LlamaServerSettings::default()
                };
                let mut server = LlamaServer::start(s)?;
                // 止められたら llama-server は drop で止まる
                let Some(waited) = server.wait_ready_unless(DEFAULT_LOAD_TIMEOUT, &stop)? else { return Ok(()) };
                tracing::info!("llama-server の準備 {:.1} 秒", waited.as_secs_f64());
                (Box::new(server.client.clone()), Some(server), cfg.llm.model.clone(), None, cfg.talk.prefill)
            }
            LlmBackend::Ollama => {
                let c = OllamaClient::new(&cfg.llm.ollama_url)?;
                c.warm(&cfg.llm.model)?;
                (Box::new(c), None, cfg.llm.model.clone(), Some(CHAT_REPEAT_PENALTY), false)
            }
        };
    // 記憶の枠は、自分で起動した llama-server だけ（動いていたものは -np 1 かもしれない）
    let memory_slot = remembers(cfg) && _server.as_ref().is_some_and(LlamaServer::started_here);
    if remembers(cfg) && _server.as_ref().is_some_and(|s| !s.started_here()) {
        tracing::warn!("llama-server を使い回すので、記憶の整理は会話と同じ枠で走る（整理のあとの最初の返答が遅くなる）");
    }
    let memory_llm = match _server.as_ref().filter(|_| memory_slot) {
        Some(s) => Some(LlmWorker::spawn(Box::new(s.client.clone()), model.clone(), cfg.llm.max_tokens, repeat_penalty, true, gen_lock.clone(), current.clone())?),
        None => None,
    };
    let llm = LlmWorker::spawn(backend, model, cfg.llm.max_tokens, repeat_penalty, memory_slot, gen_lock, current.clone())?;
    let prompt = PromptOptions { short_replies: cfg.talk.short_replies, memory_before_history: cfg.talk.memory_before_history, own_views: cfg.talk.own_views, pause_emotion: cfg.talk.pause_emotion, ..PromptOptions::default() };
    // 自分の一日は始めの先読みより先に（先読みと最初の返答に入れる）
    let own_day_job = write_own_day_at_start(memory_llm.as_ref().unwrap_or(&llm), &mut saved, cfg, &stop);
    let (warming, prefix) = if can_prefill { warm_up(&llm, &saved, &prompt, cfg, weather.as_ref()) } else { (false, None) };
    let prefills: VecDeque<PrefillJob> = prefix.as_ref().filter(|p| p.prefill_sent).map(|p| PrefillJob { warm: true, prefix: p.id }).into_iter().collect();
    let gpu_mib = loop {
        if stop.load(Ordering::Relaxed) {
            return Ok(());
        }
        match gpu.events.recv_timeout(LOAD_POLL) {
            Err(crossbeam_channel::RecvTimeoutError::Timeout) => continue,
            Ok(GpuEvent::Ready { gpu_mib, load }) => {
                tracing::info!("Whisper と TTS の読み込み {:.1} 秒", load.as_secs_f64());
                break gpu_mib;
            }
            Ok(GpuEvent::Error { what, .. }) => bail!("Whisper・TTS を読み込めない: {what}"),
            Ok(_) => {}
            Err(_) => bail!("GPU のスレッドが止まった"),
        }
    };
    // 相づちの音は、静かなときに 1 つずつ作る（prepare_clip）
    if let Some(b) = backchannel.as_mut().filter(|b| b.plays) {
        b.pending = PHRASES.iter().rev().flat_map(|(k, ps)| ps.iter().rev().map(|p| (*k, p.to_string()))).collect(); // pop で先頭（「うん」）から
    }
    let mut mic = MicStream::open(cfg.audio.mic.as_deref())?;
    // 参照はマイクを開いた直後から数える（サンプル数で時刻を揃えるため）
    let mut echo = echo_filter(cfg.audio.aec, &player, emit);
    let echo_onset = if looks_like_headphones(&player.device_name) { 0.0 } else { ECHO_ONSET_DEFAULT_SEC };
    let seg_cfg = SegmenterConfig::default();
    let block_sec = seg_cfg.block_sec;
    let voice_rate = seg_cfg.sample_rate;
    let mut seg = SpeechSegmenter::new(seg_cfg)?;
    let voice_check = voice_check(cfg, &player.device_name, voice_rate, BargeInDetector::new(cfg.talk.barge_min_sec, block_sec).need, emit);
    let recall = start_recall(cfg, saved.journal.as_ref(), emit);
    let mut c = Ctx {
        cfg,
        hotwords,
        t0: Instant::now(),
        mgr: TurnManager::new(TurnConfig { block_sec, ..TurnConfig::default() }),
        barge: BargeInDetector::new(cfg.talk.barge_min_sec, block_sec),
        voice_check,
        gpu,
        llm,
        player,
        current,
        journal: saved.journal,
        recall,
        profile: saved.profile,
        memory: saved.memory,
        prompt,
        history: saved.history,
        exchange_times: saved.exchange_times,
        body_pacer: NeedsPacer::default(),
        psyche: saved.psyche,
        weather,
        body_pending: None,
        note: None,
        style_note: None,
        reply: None,
        stt_busy: None,
        need_final: None,
        decode_info: None,
        decode_unsure: Vec::new(),
        llm_busy: false,
        marks: Marks::default(),
        can_prefill,
        echo: VecDeque::new(),
        playing_since: None,
        paused_commit: false,
        last_unsure: None,
        resume: None,
        voice_audio: None,
        piece_marks: Vec::new(),
        voice_rate,
        voice_cues: VoiceCues::default(),
        echo_onset,
        playing_until: f64::NEG_INFINITY,
        echo_source: String::new(),
        echo_check_until: f64::NEG_INFINITY,
        interrupted_full: None,
        warming,
        glean: None,
        reflection: None,
        concept_job: None,
        concepts_after: 0.0,
        own_day_job,
        glean_retry_after: 0.0,
        memory_llm,
        partial_stt: [(0.0, 0); 2],
        pending_memory: None,
        apply_quiet_since: None,
        head_deadline: None,
        backchannel,
        split_head: cfg.talk.speak_first_sentence && cfg.llm.backend == LlmBackend::Llama,
        next_prefix_id: prefix.as_ref().map_or(0, |p| p.id + 1),
        prefix,
        prefix_epoch: 0,
        prefills,
        prefetch_checked_at: f64::NEG_INFINITY,
    };
    emit(TalkEvent::Ready { gpu_mib });
    let mut last_state = c.mgr.state;
    while !stop.load(Ordering::Relaxed) {
        let mut x = mic.read(MIC_POLL)?;
        if let Some(e) = echo.as_mut() {
            match e.process(&x, mic.dropped_chunks() + c.player.dropped_reference()) {
                Ok(y) => {
                    x = y;
                    if let Some(d) = e.path().estimate() {
                        c.echo_onset = delay_of(&d).as_secs_f64();
                    }
                }
                Err(err) => {
                    tracing::error!("回り込みの除去が止まった（ここからは除去せずに続ける）: {err:#}");
                    emit(TalkEvent::Warning(format!("回り込みの除去が止まった: {err}")));
                    c.player.stop_reference();
                    echo = None;
                }
            }
        }
        on_audio(&mut c, &mut seg, &x, emit);
        on_gpu(&mut c, emit)?;
        on_llm(&mut c, emit)?;
        on_memory_llm(&mut c, emit);
        on_playback(&mut c);
        on_tick(&mut c, &seg, emit)?;
        // 記憶の適用は静かな状態が続くのを待つので、その間に次の整理が始まることがある（同じ枠なら、適用の先読みがそれを止める）
        apply_pending_memory(&mut c);
        prefetch_prefix(&mut c);
        maybe_glean(&mut c);
        if let Some(r) = &c.recall {
            r.set_may_index(recall_may_index(&c));
        }
        prepare_clip(&mut c)?;
        if c.mgr.state != last_state {
            last_state = c.mgr.state;
            emit(TalkEvent::State(last_state));
        }
    }
    c.llm.cancel_current();
    if let Some(m) = &c.memory_llm {
        m.cancel_current();
    }
    c.player.stop();
    log_partial_stt(&c.partial_stt);
    if let Some(e) = &echo {
        log_echo(e, &c.player);
    }
    Ok(())
}

/// 回り込みの除去を、設定と出力の名前から決めて用意する（切るとき・作れないときは None）
fn echo_filter(mode: AecMode, player: &Player, emit: &mut dyn FnMut(TalkEvent)) -> Option<EchoFilter> {
    let (on, why) = match mode {
        AecMode::Off => (false, "設定で切ってある"),
        AecMode::On => (true, "設定で入れてある"),
        AecMode::Auto if looks_like_headphones(&player.device_name) => (false, "出力はヘッドホン"),
        AecMode::Auto => (true, "出力はスピーカー"),
    };
    emit(TalkEvent::Info(format!("回り込みの除去: {}（{why}）", if on { "入" } else { "切" })));
    if !on {
        return None;
    }
    match EchoFilter::new(player.start_reference(), player.device_rate) {
        Ok(e) => Some(e),
        Err(err) => {
            tracing::error!("回り込みの除去を用意できない（除去せずに続ける）: {err:#}");
            emit(TalkEvent::Warning(format!("回り込みの除去を用意できない: {err}")));
            None
        }
    }
}

/// 声紋で割り込みを確かめるかを、設定と出力の名前から決めて用意する（確かめないとき・用意できないときは None）
fn voice_check(cfg: &Config, output: &str, rate: u32, need: usize, emit: &mut dyn FnMut(TalkEvent)) -> Option<VoiceCheck> {
    let (on, why) = match cfg.talk.voiceprint {
        _ if !cfg.talk.barge_in => (false, "割り込みを切ってある"),
        VoiceprintMode::Off => (false, "設定で切ってある"),
        VoiceprintMode::On => (true, "設定で入れてある"),
        VoiceprintMode::Auto if looks_like_headphones(output) => (false, "出力はヘッドホン。0.3 秒で確定する"),
        VoiceprintMode::Auto => (true, "出力はスピーカー"),
    };
    let model = match (&cfg.models.speaker_model, on) {
        (_, false) => None,
        (None, true) => {
            emit(TalkEvent::Info("声紋で割り込みを確かめない（[models] speaker_model が無い）".into()));
            return None;
        }
        (Some(m), true) => Some(m),
    };
    let Some(model) = model else {
        emit(TalkEvent::Info(format!("声紋で割り込みを確かめない（{why}）")));
        return None;
    };
    if rate != crate::speaker::fbank::SAMPLE_RATE as u32 {
        tracing::error!("声紋: マイクの音が {rate} Hz（16 kHz でないと使えない）");
        return None;
    }
    match VoiceCheck::start(model, &cfg.storage_dir().join(VOICEPRINT_FILE), need) {
        Ok(v) => {
            let state = if v.has_print() { "声紋あり" } else { "声紋はまだ無い。AI が黙っている間の発話から作る" };
            emit(TalkEvent::Info(format!("声紋で割り込みを確かめる（{why}・{state}）")));
            Some(v)
        }
        Err(err) => {
            tracing::error!("声紋を用意できない（0.3 秒で確定する）: {err:#}");
            emit(TalkEvent::Warning(format!("声紋を用意できない: {err}")));
            None
        }
    }
}

/// 回り込みの除去の処理時間・推定した遅延・クロックのずれをログに出す
fn log_echo(e: &EchoFilter, player: &Player) {
    let p = e.path();
    let Some((mean, p95, n)) = p.timing() else {
        tracing::info!("回り込みの除去: 遅延を推定できず、通しただけ（捨てた参照 {}）", player.dropped_reference());
        return;
    };
    let delay = p.estimate().map_or("?".into(), |d| format!("{} ms", delay_of(&d).as_millis()));
    let held = p.held_ms().map_or("?".into(), |(avg, max)| format!("平均 {avg:.1} ms・最大 {max:.1} ms"));
    tracing::info!(
        "回り込みの除去: 1 フレームの処理 平均 {mean:.3} ms・p95 {p95:.3} ms（{n} フレーム）・遅延 {delay}・クロックのずれ {:.1} ppm・持ち越し {held}・捨てた参照 {}",
        p.skew_ppm(),
        player.dropped_reference()
    );
}

/// 途中の文字起こしの時間を、記憶の整理と並べたときとそうでないときに分けてログに出す（並べた影響を見る）
fn log_partial_stt(stats: &[(f64, usize); 2]) {
    let avg = |(sum, n): (f64, usize)| if n > 0 { format!("{:.0} ms・{n} 回", sum / n as f64) } else { "なし".into() };
    tracing::info!("途中の文字起こし: 整理していないとき {}・記憶の整理と並べたとき {}", avg(stats[0]), avg(stats[1]));
}

/// マイクのブロックを区切り器と状態機械に通す
fn on_audio(c: &mut Ctx, seg: &mut SpeechSegmenter, x: &[f32], emit: &mut dyn FnMut(TalkEvent)) {
    let now = c.now();
    let bc_sounding = backchannel_sounding(c);
    // 相づちは返答の音ではない（スピーカーの回り込みは guard で見る）
    if !c.player.is_idle() && !bc_sounding {
        c.playing_until = now + c.cfg.talk.echo_tail_sec;
    }
    let playing = now < c.playing_until;
    if !playing {
        c.echo.clear();
        c.playing_since = None;
    } else if c.playing_since.is_none() {
        c.playing_since = Some(now);
    }
    // 回り込みがまだ届いていない間（Bluetooth で約 0.35 秒）のマイクは、回り込みの窓に入れない。
    // 入れると基準が無音で下がり、出だしの「あはは」などの回り込みで割り込みになった
    let echo_arrived = echo_arrived(c.playing_since, now, c.echo_onset);
    let audible = c.reply.as_ref().is_some_and(|r| r.enqueued > 0);
    let margin = c.cfg.talk.echo_margin_db;
    let barge_in = c.cfg.talk.barge_in;
    if let Some(b) = c.backchannel.as_mut().filter(|b| bc_sounding && !b.headphones) {
        b.guard_until = now + c.cfg.talk.echo_tail_sec;
    }
    // 相づちがマイクに回り込みうる間は、回り込みのしきい値を超えた声だけを声と数える
    let guard = c.backchannel.as_ref().is_some_and(|b| now < b.guard_until);
    let mut user_went_on = false;
    let mut actions = Vec::new();
    // 声紋で確かめるときは絞らない（回り込みでも絞って声が揺れる。本人と分かれば止めるので、絞る間も無い）
    let duck_on = c.cfg.talk.barge_in && c.cfg.talk.duck && !c.voice_check.as_ref().is_some_and(VoiceCheck::has_print);
    let rate = c.voice_rate;
    let (mgr, barge, echo, marks, player, voice_check) = (&mut c.mgr, &mut c.barge, &mut c.echo, &mut c.piece_marks, &c.player, &mut c.voice_check);
    seg.push_each(x, |closed, s| {
        let loud = if playing && !echo_arrived {
            false
        } else if playing {
            // 声を数え始めたら窓を止める（相手の声で回り込みの基準が上がらないように）
            if barge.count == 0 {
                echo.push_back(s.level_db());
                while echo.len() > ECHO_WINDOW_BLOCKS {
                    echo.pop_front();
                }
            }
            echo.len() >= ECHO_MIN_BLOCKS && s.level_db() >= s.start_threshold_db().max(percentile(echo, ECHO_PERCENTILE)) + margin
        } else {
            s.level_db() >= s.start_threshold_db()
        };
        let fired = barge.update(s.is_speaking(), loud);
        // スピーカーで鳴らしている間は、声紋で本人の声と分かるまで確定しない（#120）
        let reliable = match voice_check.as_mut() {
            Some(v) => v.update(s.is_speaking(), fired, playing, loud, s.last_block(), rate).reliable,
            None => fired,
        };
        // ダッキング（#94 手順 2）: 割り込みの数え始めで先に音を絞る。確定すれば interrupt が止め、
        // 区間が閉じて数え直しになれば戻す。声が入ってから音が小さくなるまでが、0.3 秒待ちから約 1 ブロック＋attack に縮む
        // 割り込みを切っているとき・ダッキングを切っているときは絞らない（止めないのに絞ると、声の大きさが揺れるだけになる）
        if barge.count > 0 {
            if duck_on && !player.is_idle() && player.duck() {
                tracing::info!("声を絞った（割り込みかもしれない音 {:.1} dB）", s.level_db());
            }
        } else {
            player.unduck();
        }
        if let Some(piece) = closed {
            let total_sec = piece.total_sec;
            if mgr.segment_closed(piece.audio) {
                marks.push((now, total_sec));
                if marks.len() > PIECE_MARKS_MAX {
                    marks.remove(0);
                }
            }
        }
        // 相づちは短いので回り込みの窓は使わず、開始のしきい値 + echo_margin_db で見る（koewa-suite と同じ）
        let voiced = s.last_block_voiced() && (!guard || s.level_db() >= s.start_threshold_db() + margin);
        user_went_on |= bc_sounding && s.is_speaking() && voiced;
        let b = Block { in_speech: s.is_speaking(), voiced, reliable, playing, barge_in, audible };
        actions.extend(mgr.on_block(now, b));
    });
    if user_went_on {
        stop_backchannel(c, "相手が話し続けた");
    }
    for a in actions {
        match a {
            Action::Interrupt => interrupt(c, now, emit),
            Action::CancelGeneration => cancel_generation(c),
        }
    }
}

/// 生成を捨てる（言い足し）。返答がもう履歴に入っていれば、何も聞こえていないのでその往復ごと消す
fn cancel_generation(c: &mut Ctx) {
    c.current.store(0, Ordering::SeqCst);
    c.llm.cancel_current();
    c.player.stop();
    if let Some(r) = c.reply.take() {
        if r.in_history && r.enqueued == 0 {
            c.history.truncate(c.history.len().saturating_sub(2));
            c.exchange_times.pop();
            if let Some(j) = &mut c.journal {
                j.delete(r.exchange);
            }
        }
        // 「途中でやめた」の注は、言い足しのあとの返答に使う
        if c.note.is_none() {
            c.note = r.note;
        }
    }
}

/// 読み上げを遮られた: 止めて、聞こえたところまでを履歴に残す
/// 割り込みで止めた返答の続き
struct Resume {
    at: f64,
    /// 割り込んだターン（このターンが声でなかったときだけ言い直す）
    turn: Option<u64>,
    /// 返答の全部のかたまりと、言い直しを始めるかたまり（途中まで鳴ったかたまりは頭から言い直す）
    chunks: Vec<PlannedChunk>,
    start: usize,
    emotion_marks: Vec<EmotionMark>,
    full: String,
    exchange: Option<i64>,
    user_text: String,
    calm: bool,
}

/// 割り込んでからこの秒数のうちに、その音が声でなかったと分かれば言い直す
const RESUME_WINDOW_SEC: f64 = 10.0;

/// 割り込んだ音が声でなかった（文字起こしで捨てた）: 止めた返答を、止めたかたまりから言い直す。言い直したら true。
/// 物音（食器・ドア・咳）で読み上げが止まり、そのまま黙っていた（2026-12-06 の要望）
fn resume_after_noise(c: &mut Ctx, now: f64, turn: u64) -> Result<bool> {
    let Some(r) = c.resume.take() else { return Ok(false) };
    // 止めた返答が履歴の最後に（途中でやめた印付きで）残っているときだけ
    let last_is_cut = c.history.last().is_some_and(|m| m.role == Role::Assistant && m.content.ends_with(CUT_MARK));
    if now - r.at > RESUME_WINDOW_SEC || c.reply.is_some() || r.turn != Some(turn) || !last_is_cut {
        return Ok(false);
    }
    let Some(generation) = c.mgr.begin_generation(now, turn) else { return Ok(false) };
    // 履歴と保存を全文に戻し、「途中でやめた」の注を消す（言い直すので、聞こえたことになる）
    if let Some(last) = c.history.last_mut() {
        last.content = r.full.clone();
    }
    if let Some(j) = &c.journal {
        j.update(r.exchange, &r.full, false);
    }
    c.note = None;
    c.interrupted_full = None;
    c.current.store(generation, Ordering::SeqCst);
    tracing::info!("割り込んだ音は声ではなかったので、止めた所から言い直す（「{}」から）", r.chunks.get(r.start).map_or("", |ch| ch.text.as_str()));
    let lookahead = c.cfg.talk.tts_lookahead.max(1);
    let mut reply = Reply {
        generation,
        user_text: r.user_text,
        unsure: Vec::new(),
        text: r.full,
        chunks: r.chunks,
        emotion_marks: r.emotion_marks,
        sent: r.start,
        enqueued: r.start,
        finished: r.start,
        in_history: true,
        note: None,
        exchange: r.exchange,
        marks: Marks::default(),
        messages: Vec::new(),
        raw_head: None,
        head_chunks: 0,
        continue_sent: false,
        complete: true,
        fixed: 0,
        calm: r.calm,
        resumed: Some(r.start),
    };
    while reply.sent < reply.chunks.len().min(r.start + lookahead) {
        let index = reply.sent;
        c.gpu.send(GpuJob::Tts { generation, index, text: reply.spoken(index), duration_scale: chunk_duration_scale(c.cfg, &reply, index) })?;
        reply.sent += 1;
    }
    c.reply = Some(reply);
    Ok(true)
}

fn interrupt(c: &mut Ctx, now: f64, emit: &mut dyn FnMut(TalkEvent)) {
    // 止める直前に鳴らし終えたかたまりも数える
    let done = c.player.finished();
    let playing = c.player.stop();
    c.current.store(0, Ordering::SeqCst);
    c.llm.cancel_current();
    let stopped = c.now();
    let Some(mut r) = c.reply.take() else { return };
    r.finished += done.iter().filter(|&&id| id / CHUNK_ID_BASE == r.generation).count();
    c.interrupted_full = None;
    // 回り込みの照合には、鳴らし始めていた最後のかたまりだけを使う
    let started = r.enqueued.min(r.chunks.len());
    c.echo_source = chunks_text(&r.chunks[started.saturating_sub(ECHO_RECENT_CHUNKS)..started]);
    let mut heard: String = chunks_text(&r.chunks[..r.finished.min(r.chunks.len())]);
    if let Some(p) = playing
        && p.id / CHUNK_ID_BASE == r.generation
        && let Some(chunk) = r.chunks.get((p.id % CHUNK_ID_BASE) as usize)
        && p.len > 0
    {
        let n = chunk.text.chars().count() * p.played / p.len;
        heard.extend(chunk.text.chars().take(n));
    }
    let heard = heard.trim().to_string();
    // 書き終えた返答を、往復を残したまま止めたなら、続きを取っておく（割り込んだ音が声でなかったら言い直す）
    c.resume = (r.complete && r.in_history && !heard.is_empty() && r.finished < r.chunks.len()).then(|| Resume {
        at: now,
        turn: c.mgr.turn_id(),
        chunks: r.chunks.clone(),
        start: r.finished,
        emotion_marks: r.emotion_marks.clone(),
        full: r.text.clone(),
        exchange: r.exchange,
        user_text: r.user_text.clone(),
        calm: r.calm,
    });
    // 回り込みだったときに戻すのは、往復を残したときだけ（消したあとに戻すと、一つ前の返答を書き換えてしまう）
    if r.in_history && !heard.is_empty() {
        c.interrupted_full = Some((r.text.clone(), r.exchange));
    }
    // 最初の文を鳴らしている間の割り込み: 全文の確認はまだなので、ここで確認する
    if !r.complete && r.in_history && !heard.is_empty() {
        c.style_note = style_note_for(c.cfg, &c.profile, c.journal.as_ref(), &r.text, r.fixed);
    }
    if r.in_history {
        if heard.is_empty() {
            c.history.truncate(c.history.len().saturating_sub(2));
            c.exchange_times.pop();
            if let Some(j) = &mut c.journal {
                j.delete(r.exchange);
            }
        } else if let Some(last) = c.history.last_mut() {
            last.content = format!("{heard}{CUT_MARK}");
            // 保存には印を付けない（読み込むときに印は要らない。koewa-suite の _drop_interruption_marks）
            if let Some(j) = &c.journal {
                j.update(r.exchange, &heard, true);
            }
            let tail: String = heard.chars().rev().take(HEARD_TAIL_CHARS).collect::<Vec<_>>().into_iter().rev().collect();
            c.note = Some(format!(
                "直前のあなたの返答は「{tail}」まで話したところで、相手が話し始めたので途中でやめました。相手が今言ったことに自然に応じてください。相槌・待って・訂正・確認なら一文程度で短く、新しい質問なら必要な分だけ答える。「続けて」と言われた時以外は、遮られた続きを勝手に話さない。前置きや要約もしない。（このような説明や括弧書きを返答に書かないこと）"
            ));
        }
    }
    emit(TalkEvent::Interrupted { heard });
    emit(TalkEvent::Timing(format!("割り込み: 判定から再生の停止まで {:.0} ms", (stopped - now) * 1000.0)));
}

/// ターンの音声（閉じた区間＋開いている区間）
fn turn_audio(c: &Ctx, seg: &SpeechSegmenter) -> Option<(u64, Vec<f32>, f64)> {
    let t = c.mgr.turn.as_ref()?;
    let mut audio = t.pieces.concat();
    if c.mgr.owns_open_segment() {
        audio.extend(seg.current_audio());
    }
    (!audio.is_empty()).then_some((t.id, audio, t.last_voice_at))
}

/// ターンの区間ごとの音と、直前の区間からの録音されていない秒（区間の間の実際の間を測るため）。閉じていない区間は最後に足す
fn voice_pieces(c: &Ctx, seg: &SpeechSegmenter, now: f64) -> Option<VoicePieces> {
    let t = c.mgr.turn.as_ref()?;
    let n = t.pieces.len();
    // 区間の印は、ターンに入った区間の分だけ後ろから取る（足りなければ間は 0 とする）
    let marks: &[(f64, f64)] = if c.piece_marks.len() >= n { &c.piece_marks[c.piece_marks.len() - n..] } else { &[] };
    let mut out: VoicePieces = Vec::new();
    let mut last_close: Option<f64> = None;
    for (i, p) in t.pieces.iter().enumerate() {
        let gap = match (marks.get(i), last_close) {
            (Some(&(close, total)), Some(prev)) => (close - total - prev).max(0.0),
            _ => 0.0,
        };
        last_close = marks.get(i).map(|m| m.0);
        out.push((p.clone(), gap));
    }
    if c.mgr.owns_open_segment() {
        let open = seg.current_audio();
        let total = open.len() as f64 / f64::from(c.voice_rate);
        let gap = last_close.map_or(0.0, |prev| (now - total - prev).max(0.0));
        out.push((open, gap));
    }
    (!out.is_empty()).then_some(out)
}

/// 話し終わりの判定と、文字起こしを頼むこと
fn on_tick(c: &mut Ctx, seg: &SpeechSegmenter, emit: &mut dyn FnMut(TalkEvent)) -> Result<()> {
    let now = c.now();
    let decision = c.mgr.tick(now);
    if decision.kind == DecisionKind::Hold {
        backchannel(c, seg, &decision, now);
    }
    if decision.kind == DecisionKind::Commit {
        stop_backchannel(c, "ターン確定");
        let last_voice = c.mgr.turn.as_ref().map_or(now, |t| t.last_voice_at);
        tracing::info!(
            "確定: 無音 {:.2} 秒・しきい値 {:.2} 秒・言い終わり {}・文字起こし「{}」",
            decision.silence,
            decision.threshold.unwrap_or_default(),
            decision.completeness.as_str(),
            c.mgr.best_transcript().map_or("（まだ無い）", |t| t.text.as_str())
        );
        // 言いかけで hold_sec まで待った確定か（25 秒を超えて短く切ったものは除く）
        c.paused_commit = decision.completeness == Completeness::Incomplete && decision.threshold == Some(c.mgr.cfg.hold_sec);
        // 声の様子を測る音は、確定の前（ターンの音がまだあるうち）に取っておく
        let voice_audio = c.cfg.talk.voice_cues.then(|| voice_pieces(c, seg, now)).flatten();
        if let Some(t) = c.mgr.commit(now) {
            let id = t.id;
            c.voice_audio = voice_audio.map(|a| (id, a));
            c.marks = Marks { speech_end: last_voice, commit: now, ..Marks::default() };
            match (c.mgr.reusable_transcript().cloned(), c.decode_info) {
                (Some(tr), Some((tid, until, conf, sec))) if tid == id && until >= tr.audio_until => {
                    c.marks.stt_done = now;
                    let unsure = std::mem::take(&mut c.decode_unsure);
                    final_transcript(c, id, &tr.text, conf, &unsure, sec, emit)?;
                }
                _ => c.need_final = Some(id),
            }
        }
    }
    if c.stt_busy.is_some() {
        return Ok(());
    }
    let kind = if c.need_final.is_some_and(|id| c.mgr.is_current_turn(id) && c.mgr.state == TurnState::Committed) {
        Some(SttKind::Final)
    } else if c.mgr.wants_decode(now) {
        Some(SttKind::Decode)
    } else if c.mgr.wants_partial(now) {
        Some(SttKind::Partial)
    } else {
        None
    };
    let Some(kind) = kind else { return Ok(()) };
    let Some((turn, audio, audio_until)) = turn_audio(c, seg) else { return Ok(()) };
    // 送れないのは GPU のスレッドが止まったとき（続けられない）
    c.gpu.send(GpuJob::Stt { turn, kind, audio, audio_until })?;
    c.stt_busy = Some((turn, kind));
    if kind == SttKind::Final {
        c.need_final = None;
    }
    Ok(())
}

fn on_gpu(c: &mut Ctx, emit: &mut dyn FnMut(TalkEvent)) -> Result<()> {
    while let Ok(ev) = c.gpu.events.try_recv() {
        let now = c.now();
        match ev {
            GpuEvent::Stt { turn, kind, audio_until, text, confidence, uncertain, audio_sec, elapsed } => {
                c.stt_busy = None;
                if kind == SttKind::Partial {
                    let s = &mut c.partial_stt[usize::from(c.glean.as_ref().is_some_and(|g| g.running))];
                    s.0 += elapsed.as_secs_f64() * 1e3;
                    s.1 += 1;
                }
                if !c.mgr.is_current_turn(turn) {
                    continue;
                }
                match kind {
                    SttKind::Partial => {
                        c.mgr.partial_done(now, turn, Transcript { text: text.clone(), audio_until, final_: false });
                    }
                    SttKind::Decode => {
                        c.decode_info = Some((turn, audio_until, confidence, audio_sec));
                        c.decode_unsure = uncertain;
                        c.mgr.decode_done(turn, Transcript { text: text.clone(), audio_until, final_: true });
                    }
                    SttKind::Final => {
                        c.marks.stt_done = now;
                        final_transcript(c, turn, &text, confidence, &uncertain, audio_sec, emit)?;
                    }
                }
            }
            GpuEvent::Tts { generation, index, samples, rate, .. } => on_tts(c, generation, index, &samples, rate, emit)?,
            GpuEvent::Clip { kind, phrase, samples, rate, elapsed } => on_clip(c, kind, phrase, samples, rate, elapsed),
            GpuEvent::TtsSkipped { .. } | GpuEvent::Ready { .. } => {}
            GpuEvent::Error { job, what } => match job {
                FailedJob::Load => bail!("GPU のスレッドが止まった: {what}"),
                FailedJob::Stt { turn, kind } => {
                    c.stt_busy = None;
                    emit(TalkEvent::Warning(format!("文字起こしが失敗した: {what}")));
                    // 確定用が失敗したら、そのターンは捨てる（確定したまま止まらないように）
                    if kind == SttKind::Final {
                        c.mgr.drop_turn(now, turn);
                    }
                }
                FailedJob::Tts { generation, .. } => {
                    emit(TalkEvent::Warning(format!("合成が失敗した: {what}")));
                    end_reply(c, now, generation);
                }
                FailedJob::Clip { kind } => {
                    tracing::warn!("相づち（{}）の音を作れない: {what}", kind.as_str());
                    clip_done(c);
                }
            },
        }
    }
    Ok(())
}

/// 相づちの音が 1 つできた（長すぎて使えなければ samples が None）
fn on_clip(c: &mut Ctx, kind: BackchannelKind, phrase: String, samples: Option<Vec<f32>>, rate: u32, elapsed: Duration) {
    let Some(b) = c.backchannel.as_mut() else { return };
    match samples {
        Some(s) => {
            tracing::debug!("相づち「{phrase}」: {:.2} 秒（作るのに {:.1} 秒）", s.len() as f64 / rate as f64, elapsed.as_secs_f64());
            let mut s = s;
            if c.cfg.audio.level_voice {
                level::level(&mut s, rate);
            }
            let s = s.iter().map(|v| (v * BACKCHANNEL_GAIN).clamp(-1.0, 1.0)).collect();
            b.clips.entry(kind).or_default().push((s, rate, phrase));
        }
        None => tracing::info!("相づち「{phrase}」は長すぎるので使わない"),
    }
    clip_done(c);
}

/// 静かなとき（誰も話さず、返答も先読みも文字起こしも無い）に、相づちの音を 1 つ頼む
fn prepare_clip(c: &mut Ctx) -> Result<()> {
    let quiet = c.mgr.state == TurnState::Idle && c.reply.is_none() && !c.warming && c.stt_busy.is_none() && c.player.is_idle();
    let Some(b) = c.backchannel.as_mut().filter(|b| quiet && !b.in_flight) else { return Ok(()) };
    let Some((kind, phrase)) = b.pending.pop() else { return Ok(()) };
    // 送れないのは GPU のスレッドが止まったとき（続けられない）
    c.gpu.send(GpuJob::Clip { kind, phrase, spec: BACKCHANNEL_CLIP })?;
    b.in_flight = true;
    Ok(())
}

/// 頼んだ相づちの音が返ってきた。全部できたらログに出す
fn clip_done(c: &mut Ctx) {
    let Some(b) = c.backchannel.as_mut() else { return };
    b.in_flight = false;
    if b.pending.is_empty() {
        let ready: Vec<String> = PHRASES
            .iter()
            .filter_map(|(k, _)| b.clips.get(k).map(|v| format!("{}: {}", k.as_str(), v.iter().map(|(_, _, p)| p.as_str()).collect::<Vec<_>>().join("/"))))
            .collect();
        tracing::info!("相づちを用意した: {}", if ready.is_empty() { "（なし）".into() } else { ready.join(", ") });
    }
}

/// いま鳴っているのが相づちか
fn backchannel_sounding(c: &Ctx) -> bool {
    c.player.playing().is_some_and(|p| p.id == BACKCHANNEL_CLIP_ID)
}

/// 鳴っている相づちを止める（相づちは返答が無いときだけ鳴らすので、止めても返答の音は消えない）
fn stop_backchannel(c: &mut Ctx, why: &str) {
    if backchannel_sounding(c) {
        c.player.stop();
        tracing::info!("相づちを止めた（{why}）");
    }
}

/// 間（Holding）で、相づちを鳴らすかを決め、鳴らす
fn backchannel(c: &mut Ctx, seg: &SpeechSegmenter, d: &Decision, now: f64) {
    let (Some(b), Some(t)) = (c.backchannel.as_mut(), c.mgr.turn.as_ref()) else { return };
    let text = c.mgr.best_transcript();
    let inp = BackchannelInput {
        now,
        turn_id: t.id,
        holding: c.mgr.state == TurnState::Holding,
        silence: d.silence,
        threshold: d.threshold,
        pause_started: t.last_voice_at,
        segment_open: c.mgr.owns_open_segment() || seg.is_speaking(),
        transcript_fresh: text.is_some(),
        text: text.map_or("", |x| x.text.as_str()),
        completeness: d.completeness,
        voiced_sec: t.voiced_sec,
    };
    let Some(dec) = b.policy.decide(&inp) else { return };
    let outcome = if !dec.reacts() {
        "反応しない".to_string()
    } else if !b.plays {
        "記録だけ".to_string()
    } else if c.reply.is_some() || !c.player.is_idle() {
        "ほかの音が鳴っているので鳴らさない".to_string()
    } else {
        match b.take_clip(dec.kind) {
            Some((samples, rate, phrase)) => match c.player.enqueue(BACKCHANNEL_CLIP_ID, &samples, rate) {
                Ok(()) => format!("鳴らした「{phrase}」"),
                Err(e) => format!("鳴らせない: {e:#}"),
            },
            None => "鳴らせる音がない".to_string(),
        }
    };
    log_backchannel(&dec, &inp, &outcome);
}

fn log_backchannel(dec: &BackchannelDecision, inp: &BackchannelInput, outcome: &str) {
    let n = inp.text.chars().count();
    let tail: String = inp.text.chars().skip(n.saturating_sub(BACKCHANNEL_LOG_CHARS)).collect();
    let left = inp.threshold.map(|th| format!("・確定まで {:.2} 秒", th - inp.silence)).unwrap_or_default();
    tracing::info!("相づち: ターン {} 「{tail}」 間 {:.2} 秒{left} → {} ({}) {outcome}", dec.turn_id, inp.silence, dec.kind.as_str(), dec.reason);
}

/// 返答を途中で終える（合成・再生に失敗したなど）。鳴っている分は止める
fn end_reply(c: &mut Ctx, now: f64, generation: u64) {
    if c.reply.as_ref().is_some_and(|r| r.generation == generation) {
        c.player.stop();
        c.reply = None;
        c.current.store(0, Ordering::SeqCst);
        c.mgr.finish_generation(now, generation);
    }
}

/// 記憶の整理をするか（設定で切っていなければ。往復を保存していないとできない）
fn remembers(cfg: &Config) -> bool {
    cfg.talk.remember && cfg.storage.save_history
}

/// 記憶の整理のスレッド（記憶の枠があればそちら）
fn glean_worker<'a>(c: &'a Ctx) -> &'a LlmWorker {
    c.memory_llm.as_ref().unwrap_or(&c.llm)
}

/// 記憶の思い出し（ベクトル）を立てる（[memory] retrieval = "vector" で、会話を保存しているとき）。立てられなければ従来の思い出し方で話す
fn start_recall(cfg: &Config, journal: Option<&Journal>, emit: &mut dyn FnMut(TalkEvent)) -> Option<Recall> {
    if cfg.memory.retrieval != Retrieval::Vector {
        return None;
    }
    let (Some(dir), Some(j)) = (cfg.models.embedding_dir.clone(), journal) else {
        emit(TalkEvent::Warning("記憶の思い出し（ベクトル）は会話の保存が要るので、従来の思い出し方で話す".into()));
        return None;
    };
    let rc = RecallConfig {
        embedding_dir: dir,
        db_path: j.store.path().to_path_buf(),
        voice: j.voice.clone(),
        recall_exchanges: cfg.memory.recall_exchanges,
        min_score: cfg.memory.recall_min_score as f32,
        associate: cfg.memory.associate,
    };
    match Recall::spawn(rc) {
        Ok(r) => Some(r),
        Err(e) => {
            emit(TalkEvent::Warning(format!("記憶の思い出し（ベクトル）を始められないので、従来の思い出し方で話す: {e:#}")));
            None
        }
    }
}

/// 記憶のベクトルの埋め戻しをしてよいか: 返答を作る・読み上げる・聞き取る・記憶を整理している間はしない（CPU を LLM と取り合わない）
fn recall_may_index(c: &Ctx) -> bool {
    c.reply.is_none()
        && c.player.is_idle()
        && c.now() >= c.playing_until
        && !c.llm_busy
        && !c.warming
        && c.mgr.state == TurnState::Idle
        && c.stt_busy.is_none()
        && c.glean.as_ref().is_none_or(|g| !g.running)
        && c.concept_job.as_ref().is_none_or(|k| !k.running)
}

/// いま記憶の整理を走らせてよいか
fn glean_may_run(c: &Ctx) -> bool {
    let silent = c.reply.is_none() && c.player.is_idle() && c.now() >= c.playing_until && !c.llm_busy && !c.warming;
    // 記憶の枠が無いと、前置きの先読みと同じ LLM のスレッドで走る。先読みの後ろに並べると先読みが捨てられるので、先読みが終わるまで待つ
    if c.memory_llm.is_none() && !c.prefills.is_empty() {
        return false;
    }
    // 記憶の枠でも GPU は同じ。前置きの先読みと並べると先読みが 1.5 秒 → 6.4〜6.9 秒に延びた（2026-12-04 の会話）ので、
    // いまの履歴の前置きを先読みし終えるまで待つ
    if c.memory_llm.is_some() && c.can_prefill && !prefix_prefetched(c) {
        return false;
    }
    if c.memory_llm.is_some() {
        // 記憶の枠: 相手が話している間も走らせ続ける（返答を作る・読み上げる間だけ止める。新しく始めるのは glean_may_start）
        silent && !matches!(c.mgr.state, TurnState::Committed | TurnState::Thinking | TurnState::Speaking | TurnState::Interrupted)
    } else {
        // 相手の番でも AI の番でもない（Idle。終わったターンは turn に残っている）
        silent && c.mgr.state == TurnState::Idle && c.stt_busy.is_none()
    }
}

/// いま記憶の整理などを新しく頼んで（続きを頼んで）よいか。走り出しは依頼全体を読むので重く、
/// 相手が話している間に始めると、確定した返答が 0.6〜2.3 秒遅れた（2026-12-06 の会話）。相手の番でも AI の番でもないときだけ始める
fn glean_may_start(c: &Ctx, may_run: bool) -> bool {
    may_run && c.mgr.state == TurnState::Idle
}

/// いまの履歴の前置きを先読みし終えたか（先読みが取り消し・失敗で終わったときも、送り直さないので終えたことにする）
fn prefix_prefetched(c: &Ctx) -> bool {
    c.prefills.is_empty() && c.prefix.as_ref().is_some_and(|p| p.prefill_sent && p.history.len() == c.history.len())
}

/// 走っている記憶の整理を止める（書いた所までが Paused で返ってくる）
/// 気持ちの振り返りも止める（返答を頼むとき。次の見回りを待つと、返答がその後ろで待つ）
fn pause_glean(c: &mut Ctx) {
    // 自分の一日も止める（記憶の枠が無いと、返答の依頼がその後ろで待つ）。止めたら初めから頼み直す
    if c.own_day_job.running {
        glean_worker(c).cancel_current();
    }
    if let Some(r) = &mut c.reflection
        && r.running
        && !r.pausing
    {
        r.pausing = true;
        glean_worker(c).cancel_current();
    }
    if let Some(k) = &mut c.concept_job
        && k.running
        && !k.pausing
    {
        k.pausing = true;
        glean_worker(c).cancel_current();
    }
    let Some(g) = &mut c.glean else { return };
    if g.running && !g.pausing {
        g.pausing = true;
        glean_worker(c).cancel_current();
    }
}

/// 自分の一日を書かせる仕事の様子
#[derive(Default)]
struct OwnDayJob {
    running: bool,
    /// 失敗した回数（日ごと。止められたのは数えない。話しかけられるたびに止まるので）
    attempts: usize,
    /// attempts を数えている日
    day: String,
    /// 失敗したら、この時刻まで頼まない
    retry_after: f64,
}

/// 1 日に失敗してよい回数（読めない答えが続いたらその日はやめる）
const OWN_DAY_ATTEMPTS_MAX: usize = 5;
/// 失敗したあと、次に頼むまで（秒）
const OWN_DAY_RETRY_SEC: f64 = 300.0;
/// 準備の間に一日を書き終えるのを待つ上限（秒）。ふだんは 3 秒ほど。超えたら会話の合間に書かせる
const OWN_DAY_START_TIMEOUT: Duration = Duration::from_secs(30);
/// 止めた一日の答えが届くのを待つ上限
const OWN_DAY_CANCEL_WAIT: Duration = Duration::from_secs(5);

/// 自分の一日を書かせる依頼
fn own_day_messages(profile: &Profile, psyche: &Psyche, now: f64) -> Vec<Message> {
    let name = if profile.ai_name.is_empty() { "あなた" } else { profile.ai_name.as_str() };
    let persona = [&profile.personality, &profile.background].iter().filter(|s| !s.is_empty()).map(|s| s.as_str()).collect::<Vec<_>>().join("\n");
    psyche.own_day.messages(name, &persona, &psyche.likes(), now)
}

/// 書いた一日を取っておき、心と一緒に保存する。使える所が無ければ Ok(false)
fn store_own_day(psyche: &mut Psyche, journal: Option<&Journal>, text: &str) -> Result<bool> {
    let stored = psyche.own_day.store(&parse_json_object(text)?, now_secs());
    if stored && let Some(j) = journal {
        j.save_psyche(psyche);
    }
    Ok(stored)
}

/// 準備の間に、今日の一日を書かせて待つ（始めの先読みと最初の返答に入れるため）。
/// 会話の合間に書かせると、話しかけられるたびに止まり、最初の「今日何してた?」に間に合わなかった（2026-11-30 のユーザの会話）。
/// 返すのは、会話の合間に引き継ぐ様子（失敗したら、その回数と次に頼む時刻。時刻は会話の始まりから数える）
fn write_own_day_at_start(worker: &LlmWorker, saved: &mut Saved, cfg: &Config, stop: &AtomicBool) -> OwnDayJob {
    let now = now_secs();
    let mut job = OwnDayJob { day: own_day_key(now), ..OwnDayJob::default() };
    if !own_days(cfg) || saved.journal.is_none() || saved.psyche.own_day.has(now) {
        return job;
    }
    let started = Instant::now();
    if let Err(e) = worker.send(LlmJob::OwnDay { messages: own_day_messages(&saved.profile, &saved.psyche, now) }) {
        tracing::warn!("自分の一日を頼めない: {e:#}");
        return failed_own_day(job);
    }
    tracing::info!("準備の間に自分の一日を書かせる");
    let out = loop {
        if stop.load(Ordering::Relaxed) || started.elapsed() >= OWN_DAY_START_TIMEOUT {
            worker.cancel_current();
            tracing::info!("準備の間に自分の一日を書き終えなかった（{:.1} 秒）。会話の合間に書かせる", started.elapsed().as_secs_f64());
            // 止めた答えをここで受け取っておく（会話の見回りに届くと、次に頼んだ一日を止まったものと思う）
            // 届かなければ走っていることにする（届いた答えが running を下ろしてから、次を頼む）
            if !matches!(worker.events.recv_timeout(OWN_DAY_CANCEL_WAIT), Ok(LlmEvent::OwnDayWritten { .. })) {
                tracing::warn!("止めた自分の一日の答えがまだ届かない");
                job.running = true;
            }
            return job;
        }
        match worker.events.recv_timeout(LOAD_POLL) {
            Ok(LlmEvent::OwnDayWritten { out, .. }) => break out,
            Ok(_) | Err(crossbeam_channel::RecvTimeoutError::Timeout) => {}
            Err(crossbeam_channel::RecvTimeoutError::Disconnected) => {
                tracing::warn!("自分の一日を書かせている間に LLM のスレッドが止まった");
                return job;
            }
        }
    };
    let text = match out {
        Ok(Some(t)) => t,
        Ok(None) => return job,
        Err(e) => {
            tracing::warn!("自分の一日を書けなかった（会話の合間にやり直す）: {e}");
            return failed_own_day(job);
        }
    };
    match store_own_day(&mut saved.psyche, saved.journal.as_ref(), &text) {
        Ok(true) => tracing::info!("自分の一日を書いた（準備の間・{:.1} 秒）", started.elapsed().as_secs_f64()),
        Ok(false) => {
            tracing::warn!("自分の一日の答えに使える所が無い（会話の合間にやり直す）");
            job = failed_own_day(job);
        }
        Err(e) => {
            tracing::warn!("自分の一日の答えを読めない（会話の合間にやり直す）: {e:#}");
            job = failed_own_day(job);
        }
    }
    job
}

/// 準備の間の失敗を数える（次は会話が始まって OWN_DAY_RETRY_SEC 後）
fn failed_own_day(job: OwnDayJob) -> OwnDayJob {
    OwnDayJob { attempts: job.attempts + 1, retry_after: OWN_DAY_RETRY_SEC, ..job }
}

/// 自分の一日を書かせる・止める。頼んでいる間は true（記憶の整理はその後）
fn maybe_own_day(c: &mut Ctx, may_run: bool, may_start: bool) -> bool {
    if !own_days(c.cfg) || c.journal.is_none() {
        return false;
    }
    if c.own_day_job.running {
        if !may_run {
            glean_worker(c).cancel_current();
        }
        return true;
    }
    let now = now_secs();
    if !may_start || c.psyche.own_day.has(now) || c.now() < c.own_day_job.retry_after {
        return false;
    }
    let day = own_day_key(now);
    if c.own_day_job.day != day {
        c.own_day_job = OwnDayJob { day, ..OwnDayJob::default() };
    }
    if c.own_day_job.attempts >= OWN_DAY_ATTEMPTS_MAX {
        return false;
    }
    let messages = own_day_messages(&c.profile, &c.psyche, now);
    match glean_worker(c).send(LlmJob::OwnDay { messages }) {
        Ok(()) => {
            tracing::info!("自分の一日を書かせる");
            c.own_day_job.running = true;
            true
        }
        Err(e) => {
            tracing::warn!("自分の一日を頼めない: {e:#}");
            own_day_failed(c);
            false
        }
    }
}

/// 失敗を数え、OWN_DAY_RETRY_SEC の間は頼まない
fn own_day_failed(c: &mut Ctx) {
    c.own_day_job.attempts += 1;
    c.own_day_job.retry_after = c.now() + OWN_DAY_RETRY_SEC;
}

/// 自分の一日の答え: 取っておき、心と一緒に保存する
fn on_own_day(c: &mut Ctx, out: Result<Option<String>, String>, elapsed: Duration) {
    c.own_day_job.running = false;
    let text = match out {
        Ok(Some(t)) => t,
        Ok(None) => {
            if !c.psyche.own_day.has(now_secs()) {
                tracing::info!("自分の一日を書かせるのを止めた（あとで初めから）");
            }
            return;
        }
        Err(e) => {
            tracing::warn!("自分の一日を書けなかった（{OWN_DAY_RETRY_SEC:.0} 秒後にやり直す）: {e}");
            own_day_failed(c);
            return;
        }
    };
    match store_own_day(&mut c.psyche, c.journal.as_ref(), &text) {
        Ok(true) => tracing::info!("自分の一日を書いた（{:.1} 秒）", elapsed.as_secs_f64()),
        Ok(false) => {
            tracing::warn!("自分の一日の答えに使える所が無い（{OWN_DAY_RETRY_SEC:.0} 秒後にやり直す）");
            own_day_failed(c);
        }
        Err(e) => {
            tracing::warn!("自分の一日の答えを読めない（{OWN_DAY_RETRY_SEC:.0} 秒後にやり直す）: {e:#}");
            own_day_failed(c);
        }
    }
}

/// 自分の一日を持つか。一日は心（psyche）の JSON に持つので mood も要る
/// （mood が無いと心を読み込まず、書いた一日を保存すると、保存してある気分や思い出を既定値で上書きする）
fn own_days(cfg: &Config) -> bool {
    cfg.talk.own_day && cfg.talk.mood
}

/// 自分の一日の注（[talk] own_day。無ければ空）
fn own_day_note(cfg: &Config, profile: &Profile, psyche: &Psyche) -> String {
    if !own_days(cfg) {
        return String::new();
    }
    let name = if profile.ai_name.is_empty() { "あなた" } else { profile.ai_name.as_str() };
    psyche.own_day.note(name, now_secs())
}

/// 頼む気持ちの振り返り（記憶の整理と同じく、空いているときだけ。止めたら初めから頼み直す）
struct Reflection {
    messages: Vec<Message>,
    conversation: String,
    running: bool,
    pausing: bool,
    /// 頼んだ回数
    attempts: usize,
}

/// 頼む概念の取り出し（#105 Stage 2。記憶の整理と同じく空いているときだけ。止めたら初めから頼み直す）
struct ConceptJob {
    /// 取り出し済みにする往復（秘密らしくて読ませなかったものも含む）
    ids: Vec<i64>,
    /// 読ませる往復
    turns: Vec<(i64, Turn)>,
    known: Vec<KnownConcept>,
    messages: Vec<Message>,
    running: bool,
    pausing: bool,
    attempts: usize,
}

/// 連想のための概念を取り出すか（[memory] associate。思い出しのスレッドが動いていなければ取り出しても使わない）
fn associates(c: &Ctx) -> bool {
    remembers(c.cfg) && c.cfg.memory.associate && c.recall.is_some()
}

fn reflects(cfg: &Config) -> bool {
    remembers(cfg) && cfg.talk.mood && cfg.talk.reflect
}

/// 気持ちの振り返りを頼む・止める。頼んでいる間は true（記憶の整理はその後）
fn maybe_reflect(c: &mut Ctx, may_run: bool, may_start: bool) -> bool {
    let Some(r) = &mut c.reflection else { return false };
    if r.running {
        if r.pausing || !may_run {
            // 止める指示は、LLM のスレッドが仕事を受け取る前だと届かない。止まるまで出し続ける
            r.pausing = true;
            glean_worker(c).cancel_current();
        }
        return true;
    }
    if !may_start {
        return true;
    }
    if r.attempts >= REFLECT_ATTEMPTS_MAX {
        tracing::info!("気持ちの振り返りを {REFLECT_ATTEMPTS_MAX} 回止められたので、この往復はやめる");
        c.reflection = None;
        return false;
    }
    r.attempts += 1;
    let job = LlmJob::Reflect { messages: r.messages.clone() };
    match glean_worker(c).send(job) {
        Ok(()) => {
            if let Some(r) = &mut c.reflection {
                r.running = true;
            }
        }
        Err(e) => {
            tracing::warn!("気持ちの振り返りを頼めない: {e:#}");
            c.reflection = None;
        }
    }
    true
}

/// 気持ちの振り返りの答え: 当てはめて保存する。中身はログに出さない（件数だけ）
fn on_reflected(c: &mut Ctx, out: Result<Option<String>, String>, elapsed: Duration) {
    let Some(mut r) = c.reflection.take() else { return };
    let text = match out {
        Ok(Some(t)) => t,
        Ok(None) => {
            tracing::debug!("気持ちの振り返りを止めた（あとで初めから）");
            r.running = false;
            r.pausing = false;
            c.reflection = Some(r);
            return;
        }
        Err(e) => {
            tracing::warn!("気持ちの振り返りに失敗した（この往復はやめる）: {e}");
            return;
        }
    };
    match parse_json_object(&text) {
        Ok(result) => {
            let got = c.psyche.apply_reflection(&result, &r.conversation, now_secs());
            if let Some(j) = &c.journal {
                j.save_psyche(&c.psyche);
            }
            tracing::info!(
                "気持ちを振り返った（{}・思い出 {} 件・好み {} 件・{:.1} 秒）: {}",
                got.emotion,
                got.episodes,
                got.preferences,
                elapsed.as_secs_f64(),
                c.psyche.summary()
            );
        }
        Err(e) => tracing::warn!("気持ちの振り返りの答えを読めない（この往復はやめる）: {e:#}"),
    }
}

/// 概念の取り出しを頼む・止める。頼んでいる間は true（記憶の整理はその後）。may_start: 新しく頼んでよい（記憶の整理が待っていない）
fn maybe_concepts(c: &mut Ctx, may_run: bool, may_start: bool) -> bool {
    if !associates(c) {
        return false;
    }
    if let Some(k) = &mut c.concept_job {
        if k.running {
            if k.pausing || !may_run {
                // 止める指示は、LLM のスレッドが仕事を受け取る前だと届かない。止まるまで出し続ける
                k.pausing = true;
                glean_worker(c).cancel_current();
            }
            return true;
        }
        if !may_run || !may_start {
            return false;
        }
        if k.attempts >= CONCEPT_ATTEMPTS_MAX {
            tracing::info!("概念の取り出しを {CONCEPT_ATTEMPTS_MAX} 回止められたので、この往復はあとで初めから");
            c.concept_job = None;
            c.concepts_after = c.now() + GLEAN_RETRY_SEC;
            return false;
        }
        return send_concepts(c);
    }
    if !may_run || !may_start || c.now() < c.concepts_after {
        return false;
    }
    c.concepts_after = c.now() + CONCEPT_CHECK_SEC;
    let ai_name = c.profile.ai_name.clone();
    let Some(j) = &mut c.journal else { return false };
    let prepared = (|| -> Result<Option<ConceptJob>> {
        let pending = j.store.pending_concept_turns(&j.voice, CONCEPT_BATCH_TURNS)?;
        if pending.len() < CONCEPT_BATCH_MIN {
            return Ok(None);
        }
        let ids: Vec<i64> = pending.iter().map(|(id, _)| *id).collect();
        let turns: Vec<(i64, Turn)> = pending.into_iter().filter(|(_, t)| turn_is_readable(t)).collect();
        if turns.is_empty() {
            // 読ませられる往復が無い（秘密らしいもの・舞台の印だけ）: 取り出し済みにする
            j.store.save_concepts(&j.voice, &Default::default(), &ids)?;
            return Ok(None);
        }
        let hint: String = turns.iter().map(|(_, t)| format!("{}\n{}\n", t.user, t.reply)).collect();
        let known = j.store.known_concepts(&j.voice, &hint, KNOWN_SHOWN_MAX)?;
        let plain: Vec<Turn> = turns.iter().map(|(_, t)| t.clone()).collect();
        let messages = concepts_messages(&known, &plain, &ai_name);
        Ok(Some(ConceptJob { ids, turns, known, messages, running: false, pausing: false, attempts: 0 }))
    })();
    match prepared {
        Ok(Some(k)) => {
            tracing::info!("概念の取り出しを始める（{} 往復。読ませるのは {} 往復）", k.ids.len(), k.turns.len());
            c.concept_job = Some(k);
            send_concepts(c)
        }
        Ok(None) => false,
        Err(e) => {
            tracing::warn!("概念の取り出しの準備ができない（{GLEAN_RETRY_SEC:.0} 秒後にやり直す）: {e:#}");
            c.concepts_after = c.now() + GLEAN_RETRY_SEC;
            false
        }
    }
}

/// 頼む（初めから）
fn send_concepts(c: &mut Ctx) -> bool {
    let Some(k) = &c.concept_job else { return false };
    let job = LlmJob::Associate { messages: k.messages.clone() };
    match glean_worker(c).send(job) {
        Ok(()) => {
            if let Some(k) = &mut c.concept_job {
                k.running = true;
                k.pausing = false;
                k.attempts += 1;
            }
            true
        }
        Err(e) => {
            tracing::warn!("概念の取り出しを頼めない: {e:#}");
            c.concept_job = None;
            c.concepts_after = c.now() + GLEAN_RETRY_SEC;
            false
        }
    }
}

/// 概念の取り出しの答え: 確かめて保存する（思い出しのスレッドが次の見回りで読み直す）。中身はログに出さない（数だけ）
fn on_concepts(c: &mut Ctx, out: Result<Option<String>, String>, elapsed: Duration) {
    let Some(mut k) = c.concept_job.take() else { return };
    let text = match out {
        Ok(Some(t)) => t,
        Ok(None) => {
            tracing::debug!("概念の取り出しを止めた（あとで初めから）");
            k.running = false;
            k.pausing = false;
            c.concept_job = Some(k);
            return;
        }
        Err(e) => {
            tracing::warn!("概念の取り出しに失敗した（{GLEAN_RETRY_SEC:.0} 秒後にやり直す）: {e}");
            c.concepts_after = c.now() + GLEAN_RETRY_SEC;
            return;
        }
    };
    // 訂正された聞き違いは、本人・AI の名前と同じく概念にしない。あいまいに聞こえた語は、その往復では出てきたと数えない
    let (misheard, unsure) = match &c.journal {
        Some(j) => (
            j.store.misheard_words(&j.voice).unwrap_or_else(|e| {
                tracing::warn!("聞き違いの記録を読めない: {e:#}");
                Vec::new()
            }),
            j.store.unsure_words(&k.ids).unwrap_or_else(|e| {
                tracing::warn!("あいまいだった語を読めない: {e:#}");
                HashMap::new()
            }),
        ),
        None => (Vec::new(), HashMap::new()),
    };
    let exclude = [c.profile.ai_name.as_str(), c.profile.user_name.as_str(), c.profile.user_call.as_str()];
    // 訂正された聞き違いは、どの往復でもあいまいな語として扱う（「愛知県」のように含む言い方も外れる）
    let mut unsure = unsure;
    for id in &k.ids {
        unsure.entry(*id).or_default().extend(misheard.iter().cloned());
    }
    // 読めない答えは、その往復を空のまま取り出し済みにする（同じ往復で失敗し続けて、先へ進まなくならないように）
    let x = match parse_json_object(&text) {
        Ok(result) => parse_concepts(&result, &k.turns, &k.known, &exclude, &unsure),
        Err(e) => {
            tracing::warn!("概念の取り出しの答えを読めない（この {} 往復は飛ばす）: {e:#}", k.ids.len());
            Default::default()
        }
    };
    let Some(j) = &mut c.journal else { return };
    let phrases = x.phrases.len();
    match j.store.save_concepts(&j.voice, &x, &k.ids).and_then(|saved| Ok((saved, j.store.count_pending_concepts(&j.voice)?))) {
        Ok((saved, left)) => {
            // 呼び方・口癖が増えたかもしれない（文字起こしの語彙は、次に起動したときに足す）
            j.refresh_vocab();
            tracing::info!(
                "概念を取り出した: 新しく {} 個・まとめた {} 個・関係 {} 本・口癖の候補 {phrases} 個（{} 往復・{:.1} 秒・止めた {} 回）。残り {left} 往復",
                saved.added,
                saved.merged,
                saved.relations,
                k.ids.len(),
                elapsed.as_secs_f64(),
                k.attempts.saturating_sub(1)
            )
        }
        Err(e) => {
            tracing::warn!("取り出した概念を保存できない（{GLEAN_RETRY_SEC:.0} 秒後にやり直す）: {e:#}");
            c.concepts_after = c.now() + GLEAN_RETRY_SEC;
        }
    }
}

/// 記憶の整理を頼む・止める・続きを頼む
fn maybe_glean(c: &mut Ctx) {
    let may_run = glean_may_run(c);
    let may_start = glean_may_start(c, may_run);
    if maybe_own_day(c, may_run, may_start) {
        return;
    }
    if !remembers(c.cfg) {
        return;
    }
    if maybe_reflect(c, may_run, may_start) {
        return;
    }
    let glean_due = c.glean.is_some() || c.journal.as_ref().is_some_and(|j| j.unmemorized >= EXTRACT_EVERY);
    if maybe_concepts(c, may_run, may_start && !glean_due) {
        return;
    }
    if let Some(g) = &c.glean {
        if g.running {
            if g.pausing {
                // 止める指示は、LLM のスレッドが仕事を受け取る前だと届かない。止まるまで出し続ける（何度出してもよい）
                glean_worker(c).cancel_current();
            } else if !may_run {
                pause_glean(c);
            }
        } else if may_start && c.now() >= c.glean_retry_after {
            resume_glean(c);
        }
        return;
    }
    if !may_start || c.now() < c.glean_retry_after {
        return;
    }
    let Some(j) = &c.journal else { return };
    if j.unmemorized < EXTRACT_EVERY {
        return;
    }
    let prepared = (|| -> Result<Option<Glean>> {
        let pending = j.store.pending_turns(&j.voice, crate::llm::memory::BATCH_TURNS)?;
        let (ids, turns): (Vec<i64>, Vec<_>) = pending.into_iter().unzip();
        let turns = batch(&turns).to_vec();
        if turns.is_empty() {
            return Ok(None);
        }
        let state = j.store.memory_state(&j.voice, &c.profile)?;
        let mut req = glean_request(&state, &turns);
        let ids = ids[..turns.len()].to_vec();
        // あいまいに聞こえた語と訂正された聞き違い: 名前にせず、また話したとして強めず、気持ちの強さも付けない
        req.unsure = j.store.unsure_words(&ids)?.into_values().flatten().chain(j.store.misheard_words(&j.voice)?).collect();
        Ok(Some(Glean { req, turns, state, ids, partial: String::new(), running: false, pausing: false, pauses: 0, check: None, history_len: c.history.len() }))
    })();
    match prepared {
        Ok(Some(g)) => {
            tracing::info!("記憶の整理を始める（{} 往復）", g.ids.len());
            c.glean = Some(g);
            resume_glean(c);
        }
        Ok(None) => {
            if let Some(j) = &mut c.journal {
                j.unmemorized = 0;
            }
        }
        Err(e) => {
            tracing::warn!("記憶の整理の準備ができない（次の機会にやり直す）: {e:#}");
            if let Some(j) = &mut c.journal {
                j.unmemorized = 0;
            }
        }
    }
}

/// 頼む（初めてか、止めた所から続き）
fn resume_glean(c: &mut Ctx) {
    let Some(g) = &c.glean else { return };
    let job = match &g.check {
        Some(k) => LlmJob::Check { messages: k.messages.clone() },
        None => LlmJob::Glean { messages: g.req.messages.clone(), partial: g.partial.clone() },
    };
    match glean_worker(c).send(job) {
        Ok(()) => {
            if let Some(g) = &mut c.glean {
                g.running = true;
                g.pausing = false;
            }
        }
        Err(e) => {
            tracing::warn!("記憶の整理を頼めない: {e:#}");
            c.glean = None;
            c.glean_retry_after = c.now() + GLEAN_RETRY_SEC;
        }
    }
}

/// 記憶の枠のスレッドからの知らせ
fn on_memory_llm(c: &mut Ctx, emit: &mut dyn FnMut(TalkEvent)) {
    let events: Vec<LlmEvent> = c.memory_llm.as_ref().map(|m| m.events.try_iter().collect()).unwrap_or_default();
    for ev in events {
        match ev {
            LlmEvent::Gleaned { out, elapsed } => on_gleaned(c, out, elapsed, emit),
            LlmEvent::Checked { out, elapsed } => on_checked(c, out, elapsed, emit),
            LlmEvent::Reflected { out, elapsed } => on_reflected(c, out, elapsed),
            LlmEvent::OwnDayWritten { out, elapsed } => on_own_day(c, out, elapsed),
            LlmEvent::Associated { out, elapsed } => on_concepts(c, out, elapsed),
            _ => tracing::debug!("記憶の枠のスレッドから、整理でない知らせ"),
        }
    }
}

/// 記憶の整理の答え: 当てはめて保存し、次の依頼から使う。画面には件数だけ知らせる（AI だけが根拠で落とした文は、判定の見直し用にログに残る）
fn on_gleaned(c: &mut Ctx, out: Result<GleanOut, String>, elapsed: Duration, emit: &mut dyn FnMut(TalkEvent)) {
    let Some(mut g) = c.glean.take() else { return };
    let text = match out {
        Ok(GleanOut::Done(t)) => t,
        Ok(GleanOut::Paused(partial)) => {
            g.pauses += 1;
            tracing::info!("記憶の整理を止めた（{} 文字まで書いた。続きはあとで）", partial.chars().count());
            g.partial = partial;
            g.running = false;
            g.pausing = false;
            c.glean = Some(g);
            return;
        }
        Err(e) => {
            tracing::warn!("記憶の整理に失敗した（{GLEAN_RETRY_SEC:.0} 秒後にやり直す）: {e}");
            c.glean_retry_after = c.now() + GLEAN_RETRY_SEC;
            return;
        }
    };
    let result = match parse_json_object(&text) {
        Ok(r) => r,
        Err(e) => {
            tracing::warn!("記憶の整理の答えを読めない（{GLEAN_RETRY_SEC:.0} 秒後にやり直す）: {e:#}");
            c.glean_retry_after = c.now() + GLEAN_RETRY_SEC;
            return;
        }
    };
    let candidates = doubtful(&result, &g.req);
    if !candidates.is_empty() {
        // 落とす前に、相手が話したことかを同じ LLM に確かめる。頼むのは次の空き時間（maybe_glean）
        let messages = check_messages(&g.turns, &candidates);
        g.check = Some(Check { result, candidates, messages, stopped: 0 });
        g.running = false;
        g.pausing = false;
        c.glean = Some(g);
        return;
    }
    finish_glean(c, g, &result, &HashSet::new(), elapsed, emit);
}

/// 確認の答え: true の候補は覚える。何度も止められた・失敗したときは、確かめずに言葉の数の判定のまま当てはめる
fn on_checked(c: &mut Ctx, out: Result<Option<String>, String>, elapsed: Duration, emit: &mut dyn FnMut(TalkEvent)) {
    let Some(mut g) = c.glean.take() else { return };
    let Some(mut k) = g.check.take() else {
        c.glean = Some(g);
        return;
    };
    let approved = match out {
        Ok(Some(text)) => match parse_json_object(&text) {
            Ok(answer) => approved_by_check(&answer, &k.candidates),
            Err(e) => {
                tracing::warn!("記憶の確認の答えを読めない（確かめずに当てはめる）: {e:#}");
                HashSet::new()
            }
        },
        Ok(None) => {
            k.stopped += 1;
            if k.stopped < CHECK_STOPS_MAX {
                g.check = Some(k);
                g.running = false;
                g.pausing = false;
                g.pauses += 1;
                c.glean = Some(g);
                return;
            }
            tracing::info!("記憶の確認を {CHECK_STOPS_MAX} 回止められたので、確かめずに当てはめる");
            HashSet::new()
        }
        Err(e) => {
            tracing::warn!("記憶の確認に失敗した（確かめずに当てはめる）: {e}");
            HashSet::new()
        }
    };
    tracing::info!("記憶の確認: 落ちかけた {} 件のうち {} 件は相手の話だった（{:.1} 秒）", k.candidates.len(), approved.len(), elapsed.as_secs_f64());
    finish_glean(c, g, &k.result, &approved, elapsed, emit);
}

/// 記憶の整理で書く強さとあらすじの章: 新しく覚えたことの気持ちの強さ（その話をした相手の発言から）・また話したこと・書き足した文
fn learned_of(before: &MemoryState, g: &Glean, applied: &Applied) -> Learned {
    let old: HashSet<&String> = before.facts.iter().collect();
    let unclear = |f: &str| mentions_unclear(f, &g.req.unsure);
    let intensity = g.state.facts.iter().filter(|f| !old.contains(f)).map(|f| (f.clone(), if unclear(f) { 0.0 } else { fact_intensity(f, &g.turns) })).collect();
    Learned { intensity, reinforced: applied.reinforced.clone(), summary_added: applied.summary_added.clone(), period: period_of(g.req.at), now: now_secs() }
}

/// 整理の答えを記憶に当てはめて保存し、次の依頼から使う
fn finish_glean(c: &mut Ctx, mut g: Glean, result: &serde_json::Map<String, serde_json::Value>, approved: &HashSet<String>, elapsed: Duration, emit: &mut dyn FnMut(TalkEvent)) {
    let Some(j) = &mut c.journal else { return };
    let before = g.state.clone();
    let applied = apply_checked_glean(&mut g.state, result, &g.req, approved);
    let learned = learned_of(&before, &g, &applied);
    let saved = j.store.save_glean(&j.voice, &before, &g.state, &g.ids, &learned).and_then(|backup| {
        if let Some(b) = backup {
            tracing::info!("記憶を書き換える前にバックアップした: {}", b.display());
        }
        let memory = j.store.memory(&j.voice)?;
        let profile = if applied.names_changed { j.store.profile(&j.voice)? } else { None };
        Ok((memory, profile, j.store.count_pending(&j.voice)?))
    });
    let (memory, profile, pending) = match saved {
        Ok(x) => x,
        Err(e) => {
            emit(TalkEvent::Warning(format!("覚えたことを保存できない（{GLEAN_RETRY_SEC:.0} 秒後にやり直す）: {e:#}")));
            c.glean_retry_after = c.now() + GLEAN_RETRY_SEC;
            return;
        }
    };
    j.unmemorized = pending;
    log_partial_stt(&c.partial_stt);
    if reflects(c.cfg) {
        // 同じ往復で気持ちを振り返る（AI 自身の発言も見せる。自分の好みは自分の言葉から決まる）
        let name = profile.as_ref().unwrap_or(&c.profile).ai_name.clone();
        let name = if name.is_empty() { "話し相手".to_string() } else { name };
        let turns: Vec<(String, String)> = g.turns.iter().map(|t| (t.user.clone(), t.reply.clone())).collect();
        let (messages, conversation) = reflect_messages(&c.psyche, &name, &turns);
        c.reflection = Some(Reflection { messages, conversation, running: false, pausing: false, attempts: 0 });
    }
    // 名前が変わっていれば、前に待っていた分より新しい
    let profile = profile.or_else(|| c.pending_memory.take().and_then(|(_, p)| p));
    c.pending_memory = Some((memory, profile));
    // 前置きの記憶を待たせられるのは、整理した一番古い往復が履歴の窓から出るまで（待っている分があれば早い方）
    let deadline = head_deadline(g.history_len, g.ids.len(), c.cfg.memory.history_turns);
    c.head_deadline = Some(c.head_deadline.map_or(deadline, |d| d.min(deadline)));
    emit(TalkEvent::Info(format!(
        "覚えた: 新しく {} 件・基本情報 {} 件・また聞いて強めた {} 件・古くなった記憶を {} 件保管した{}（{} 往復・最後の {:.1} 秒・途中で {} 回止めた）",
        applied.added,
        applied.user_added,
        applied.reinforced.len(),
        applied.removed,
        if applied.summary_changed { "・あらすじに書き足した" } else { "" },
        g.ids.len(),
        elapsed.as_secs_f64(),
        g.pauses
    )));
    apply_pending_memory(c);
}

/// 前置きに入る記憶（あらすじ・基本情報）が同じか（facts は依頼ごとの注なので見ない）
fn same_head_memory(a: &Memory, b: &Memory) -> bool {
    a.summary == b.summary && a.user_facts == b.user_facts
}

/// 待たせていた前置きの記憶を、もう入れるか: 名前が変わった・整理した往復が窓から出そう（期限が無ければすぐ）・長く静か
fn head_apply_due(profile_changed: bool, history_len: usize, deadline: Option<usize>, quiet_for: f64) -> bool {
    profile_changed || deadline.is_none_or(|d| history_len >= d) || quiet_for >= HEAD_APPLY_QUIET_SEC
}

/// 前置きの記憶を入れる期限（履歴のメッセージ数）: 整理した一番古い往復が、履歴の窓（少なくとも history_turns 往復）から
/// 出る 1 往復前。history_len は整理を頼み始めたときの履歴のメッセージ数、gleaned は整理した往復の数（新しい往復の順に並ぶ）。
/// 前の会話の往復を含むと 0 に寄るので、早めに入れる側に倒れる
fn head_deadline(history_len: usize, gleaned: usize, history_turns: usize) -> usize {
    let oldest = history_len.saturating_sub(gleaned * 2);
    oldest + (history_turns * 2).saturating_sub(2)
}

/// 履歴の窓に入っている往復の数。思い出しはこの分の新しい往復を除き、窓の外の往復だけを添える（#105 Stage 5）。
/// 以前は窓に入りうる最大（12 + 4 往復）を除いていたので、窓が 12 往復のとき 13〜16 往復前の話は、窓にも思い出しにも入らなかった
fn window_exchanges(history: &[Message], m: &crate::config::MemoryConfig) -> usize {
    history_window(history, 0, m.history_turns, m.history_step).iter().filter(|x| x.role == Role::Assistant).count()
}

/// 静かな状態が APPLY_QUIET_SEC 続いたら true。静かでなくなったら数え直す
fn quiet_long_enough(since: &mut Option<f64>, quiet: bool, now: f64) -> bool {
    if !quiet {
        *since = None;
        return false;
    }
    now - *since.get_or_insert(now) >= APPLY_QUIET_SEC
}

/// 保存した記憶を、静かな状態（誰も話さず、返答も先読みも無い）が続いたらプロンプトへ入れ、すぐ読み直させておく
fn apply_pending_memory(c: &mut Ctx) {
    // 振り返りが同じスレッドで走っている間は、先読みで止めない（記憶の枠が無いとき）
    let reflecting = c.memory_llm.is_none() && (c.reflection.as_ref().is_some_and(|r| r.running) || c.own_day_job.running || c.concept_job.as_ref().is_some_and(|k| k.running));
    let quiet = c.mgr.state == TurnState::Idle
        && c.reply.is_none()
        && !c.llm_busy
        && !c.warming
        && c.prefills.is_empty()
        && !reflecting
        && c.stt_busy.is_none()
        && c.player.is_idle()
        && c.now() >= c.playing_until;
    if c.pending_memory.is_none() {
        c.apply_quiet_since = None;
        return;
    }
    let now = c.now();
    if !quiet_long_enough(&mut c.apply_quiet_since, quiet, now) {
        return;
    }
    let quiet_for = c.apply_quiet_since.map_or(0.0, |s| now - s);
    let Some((memory, profile)) = c.pending_memory.take() else { return };
    // 前置きに入る記憶（あらすじ・基本情報）が変わると、llama-server が依頼の全部（約 4,400 トークン・約 7 秒）を読み直す。
    // 書き足したあらすじの元の往復はまだ履歴の窓にあるので、窓から出る前か、長く静かなときまで待たせ、
    // それまでは依頼ごとに選ぶ facts だけを入れる（前置きは変わらない）。名前が変わったときはすぐ入れる
    // max_facts が None なら facts もシステムプロンプトに入る（前置きが変わる）
    let facts_in_tail = c.prompt.max_facts.is_some();
    let head_same = facts_in_tail && profile.is_none() && same_head_memory(&c.memory, &memory);
    let due = head_apply_due(profile.is_some(), c.history.len(), c.head_deadline, quiet_for);
    if facts_in_tail && !head_same && !due {
        if c.memory.facts != memory.facts || c.memory.faded != memory.faded {
            c.memory.facts.clone_from(&memory.facts);
            c.memory.faded.clone_from(&memory.faded);
            tracing::info!("覚えたことを依頼ごとの注に入れた（あらすじ・基本情報は、その往復が履歴の窓から出る前か、長く静かなときに入れる）");
        }
        c.pending_memory = Some((memory, None));
        return;
    }
    c.apply_quiet_since = None;
    c.head_deadline = None;
    if head_same {
        // 前置きは変わらない: 読み直させない
        c.memory = memory;
        tracing::info!("覚えたことを依頼ごとの注に入れた（前置きは変わらない）");
        return;
    }
    c.memory = memory;
    if let Some(p) = profile {
        c.profile = c.cfg.profile.apply(p);
    }
    tracing::info!("覚えたことをプロンプトに入れた");
    // 前置きが変わる（システムプロンプトか、履歴の前の記憶）ので、作り直して読ませておく
    c.prefix_epoch += 1;
    if c.can_prefill {
        new_prefix(c);
        send_prefix_prefill(c, true);
    }
}

/// Whisper・TTS を読み込んでいる間に、システムプロンプトと読み込んだ履歴（と安定の注）を先に読ませておく。頼めたかと、読ませた前置きを返す。
/// 最初の返答の依頼は約 3,300 トークンで、読むのに 6 秒かかる。準備ができてから頼むと、最初の返答の依頼が読み直す。
/// 前置きは返答の依頼と同じ作り方（build_prefix）なので、履歴などが変わらなければ、そのまま使い回される
fn warm_up(llm: &LlmWorker, saved: &Saved, prompt: &PromptOptions, cfg: &Config, weather: Option<&WeatherSource>) -> (bool, Option<PrefixSnapshot>) {
    let inputs = PrefixInputs {
        cfg,
        prompt,
        profile: &saved.profile,
        memory: &saved.memory,
        psyche: &saved.psyche,
        history: &saved.history,
        exchange_times: &saved.exchange_times,
        weather,
        pacer: &NeedsPacer::default(),
        epoch: 0,
    };
    let mut prefix = build_prefix_snapshot(&inputs, 0, now_secs());
    match llm.send(LlmJob::Prefill { messages: prefix.messages.clone() }) {
        Ok(()) => {
            prefix.prefill_sent = true;
            (true, Some(prefix))
        }
        Err(e) => {
            tracing::warn!("始めの先読みを頼めない: {e:#}");
            (false, Some(prefix))
        }
    }
}

/// 前置きを作るのに使うもの
struct PrefixInputs<'a> {
    cfg: &'a Config,
    prompt: &'a PromptOptions,
    profile: &'a Profile,
    memory: &'a Memory,
    psyche: &'a Psyche,
    history: &'a [Message],
    exchange_times: &'a [f64],
    weather: Option<&'a WeatherSource>,
    pacer: &'a NeedsPacer,
    epoch: u64,
}

/// 天気の注（無ければ空）
fn weather_note(weather: Option<&WeatherSource>, wall: f64) -> String {
    weather.map(|w| w.note(wall)).unwrap_or_default()
}

/// 前置きを作る: [システムプロンプト, 履歴の窓（自分の一日・境目の印つき）, 安定の注（時間の流れ・天気・体の感じ・書き出し）]
fn build_prefix_snapshot(i: &PrefixInputs, id: u64, wall: f64) -> PrefixSnapshot {
    let head = own_day_note(i.cfg, i.profile, i.psyche);
    let (recent, mut notes) = timed_history(i.history, i.exchange_times, &i.cfg.memory, i.cfg.talk.time_sense, &head);
    let weather = weather_note(i.weather, wall);
    notes.extend(Some(weather.clone()).filter(|n| !n.is_empty()));
    let body = body_state(i.cfg, i.profile, i.exchange_times, i.pacer);
    notes.extend(body.note);
    let psyche_note = stable_psyche_note(i.cfg, i.profile, i.psyche);
    notes.extend(Some(psyche_note.clone()).filter(|n| !n.is_empty()));
    let messages = build_prefix(i.profile, i.memory, i.prompt, &recent, &notes);
    // 末尾の安定の注（書き出しの注も）の文字数
    let n_stable = notes.iter().filter(|n| !n.is_empty()).count() + usize::from(i.prompt.own_views && !opener_note(&recent).is_empty());
    let stable_chars = messages[messages.len().saturating_sub(n_stable)..].iter().map(|m| m.content.chars().count()).sum();
    PrefixSnapshot {
        id,
        built_at: wall,
        history: i.history.to_vec(),
        exchange_times: i.exchange_times.to_vec(),
        epoch: i.epoch,
        head,
        weather,
        psyche_note,
        recent,
        messages,
        body_picked: body.picked,
        stable_chars,
        prefill_sent: false,
        prefill_done: None,
    }
}

/// 前置きを作り直す（c.prefix を置き換える）
fn new_prefix(c: &mut Ctx) {
    c.prefix = Some(make_prefix(c));
}

/// いまの状態から前置きを作る
fn make_prefix(c: &mut Ctx) -> PrefixSnapshot {
    let id = c.next_prefix_id;
    c.next_prefix_id += 1;
    let inputs = PrefixInputs {
        cfg: c.cfg,
        prompt: &c.prompt,
        profile: &c.profile,
        memory: &c.memory,
        psyche: &c.psyche,
        history: &c.history,
        exchange_times: &c.exchange_times,
        weather: c.weather.as_ref(),
        pacer: &c.body_pacer,
        epoch: c.prefix_epoch,
    };
    build_prefix_snapshot(&inputs, id, now_secs())
}

/// 使える（problem が None）前置きならそのまま、そうでなければ build で作り直す
fn reuse_or_rebuild(old: Option<PrefixSnapshot>, problem: Option<&str>, build: impl FnOnce() -> PrefixSnapshot) -> PrefixSnapshot {
    match (problem, old) {
        (None, Some(p)) => p,
        _ => build(),
    }
}

/// 返答の依頼のメッセージ: 前置きのメッセージ＋ build_tail。あわせて、変わる注（覚えていること・日時・変わる注）の文字数を返す
#[allow(clippy::too_many_arguments)]
fn request_messages(
    prefix: &PrefixSnapshot,
    profile: &Profile,
    memory: &Memory,
    prompt: &PromptOptions,
    user_text: &str,
    now: &LocalTime,
    volatile: &[String],
    recalled: Option<&Recalled>,
) -> (Vec<Message>, usize, Vec<String>) {
    let (tail, recalled_facts) = build_tail_with(profile, memory, prompt, &prefix.recent, user_text, now, volatile, recalled);
    let volatile_chars = tail[..tail.len().saturating_sub(1)].iter().map(|m| m.content.chars().count()).sum();
    let mut messages = prefix.messages.clone();
    messages.extend(tail);
    (messages, volatile_chars, recalled_facts)
}

/// 前置きを使ってよいか確かめる、いまの状態
struct PrefixKey<'a> {
    history: &'a [Message],
    exchange_times: &'a [f64],
    epoch: u64,
    head: &'a str,
    weather: &'a str,
    psyche_note: &'a str,
}

impl PrefixSnapshot {
    /// この前置きが使えない理由（使えるなら None）。履歴の中身が変わったか・記憶を入れたか・一日の注か天気の注が変わったか・古いか。
    /// 時間の流れと体の感じは、変わるたびには作り直さない（PREFIX_MAX_AGE_SEC まで）
    fn problem(&self, now: &PrefixKey, wall: f64) -> Option<String> {
        if self.history != now.history || self.exchange_times != now.exchange_times {
            return Some("履歴が変わった".into());
        }
        if self.epoch != now.epoch {
            return Some("記憶を入れた".into());
        }
        if self.head != now.head {
            return Some("自分の一日の注が変わった".into());
        }
        if self.weather != now.weather {
            return Some("天気の注が変わった".into());
        }
        if self.psyche_note != now.psyche_note {
            return Some("内面の注（距離感・話し方の実例）が変わった".into());
        }
        let age = wall - self.built_at;
        (age > PREFIX_MAX_AGE_SEC).then(|| format!("古い（{:.0} 分前）", age / 60.0))
    }
}

/// いまの前置きが使えない理由（使えるなら None）
fn prefix_problem(c: &Ctx, wall: f64) -> Option<String> {
    let Some(p) = &c.prefix else { return Some("まだ作っていない".into()) };
    let head = own_day_note(c.cfg, &c.profile, &c.psyche);
    let weather = weather_note(c.weather.as_ref(), wall);
    let psyche_note = stable_psyche_note(c.cfg, &c.profile, &c.psyche);
    p.problem(&PrefixKey { history: &c.history, exchange_times: &c.exchange_times, epoch: c.prefix_epoch, head: &head, weather: &weather, psyche_note: &psyche_note }, wall)
}

/// 前置きを先読みさせる。warm なら、終わるまで返答の依頼で取り消さない（記憶を入れたとき）
fn send_prefix_prefill(c: &mut Ctx, warm: bool) {
    let Some(p) = c.prefix.as_mut() else { return };
    // 頼めなくても、同じ前置きを何度も頼み直さない
    p.prefill_sent = true;
    match c.llm.send(LlmJob::Prefill { messages: p.messages.clone() }) {
        Ok(()) => {
            c.prefills.push_back(PrefillJob { warm, prefix: p.id });
            c.warming |= warm;
        }
        Err(e) => tracing::warn!("前置きの先読みを頼めない: {e:#}"),
    }
}

/// 返答が終わって静かになったら、次の依頼の前置き（履歴の窓と安定の注）を 1 回だけ読ませておく。
/// 相手が話している間は読ませ直さない（途中の文字起こしごとに読ませると、毎回取り消され、返答の依頼がそれを待った）。
/// 新しい履歴の窓は、ここで初めて読まれる（窓が 4 往復ごとに動く回の読み直しも、空き時間に済む）
fn prefetch_prefix(c: &mut Ctx) {
    if !c.can_prefill || c.now() - c.prefetch_checked_at < PREFETCH_CHECK_SEC {
        return;
    }
    // 返答を作る・読み上げる間は GPU を渡す（TTS と LLM を同時に動かさない）
    let silent = c.reply.is_none() && c.player.is_idle() && c.now() >= c.playing_until && !c.llm_busy && !c.warming;
    // 相づちの音を合成している間・記憶の枠が無いときの整理（同じ LLM のスレッド）が走っている間は待つ
    let clip = c.backchannel.as_ref().is_some_and(|b| b.in_flight);
    let shared_job = c.memory_llm.is_none()
        && (c.glean.as_ref().is_some_and(|g| g.running) || c.reflection.as_ref().is_some_and(|r| r.running) || c.own_day_job.running || c.concept_job.as_ref().is_some_and(|k| k.running));
    if !silent || clip || shared_job || matches!(c.mgr.state, TurnState::Committed | TurnState::Thinking | TurnState::Speaking | TurnState::Interrupted) {
        return;
    }
    c.prefetch_checked_at = c.now();
    let problem = prefix_problem(c, now_secs());
    if problem.is_none() && c.prefix.as_ref().is_some_and(|p| p.prefill_sent) {
        return;
    }
    if problem.is_some() {
        new_prefix(c);
    }
    send_prefix_prefill(c, false);
}

/// 先読み 1 回のログの行。返答を待たせた読み直しを、後からログで追えるようにする。時間は GPU の順番待ち（合成中）を含む。未完了は取り消しか失敗（失敗は直前に warn が出る）
fn prefill_line(warm: bool, done: Option<PrefillStats>, elapsed: Duration) -> String {
    let kind = if warm { "始めの先読み" } else { "先読み" };
    let ms = elapsed.as_secs_f64() * 1e3;
    match done {
        Some(s) => format!("{kind} 済み {ms:.0} ms（読んだ {}・使い回し {}）", s.read, s.cached),
        None => format!("{kind} 未完了 {ms:.0} ms"),
    }
}

/// 履歴に往復を入れたときに、その日時を残す（履歴の往復と 1 対 1。取り消しで履歴から消すときは pop する）
fn record_exchange_time(times: &mut Vec<f64>) {
    times.push(now_secs());
    if times.len() > EXCHANGE_TIMES_KEPT {
        times.remove(0);
    }
}

/// 依頼に使う履歴の窓と、時間の流れの注。time_sense なら、窓に前回の会話との境目の印を入れ、注を返す。
/// head（自分の一日の注）は窓の前に置く。変わるのは一日の区切り（7・12・17・20 時）と書いたときだけなので、
/// 履歴の後ろに置いて毎回読み直させるより速い（koewa-suite も履歴の前）
fn timed_history(history: &[Message], exchange_times: &[f64], m: &crate::config::MemoryConfig, time_sense: bool, head: &str) -> (Vec<Message>, Vec<String>) {
    let (mut recent, notes) = timed_window(history, exchange_times, m, time_sense);
    if !head.is_empty() {
        recent.insert(0, Message::new(Role::System, head));
    }
    (recent, notes)
}

fn timed_window(history: &[Message], exchange_times: &[f64], m: &crate::config::MemoryConfig, time_sense: bool) -> (Vec<Message>, Vec<String>) {
    let window = history_window(history, 0, m.history_turns, m.history_step);
    let now = local_time(now_secs());
    let (true, Some(now)) = (time_sense, now) else {
        if time_sense {
            tracing::warn!("いまの時刻を現地の日時にできないので、時間の流れの注を入れない");
        }
        return (window.to_vec(), Vec::new());
    };
    let times = local_times(exchange_times);
    let recent = window_with_break(history, window.len(), &times, now);
    // 前のやりとりから空いたことの注は、返事をする時刻で決まるので入れない（pause_note で依頼のときに作る）
    let (note, _) = timeline_notes(&times, now);
    (recent, if note.is_empty() { Vec::new() } else { vec![note] })
}

/// 往復の日時を現地の日時に（読めないものはログに出して捨てる）
fn local_times(exchange_times: &[f64]) -> Vec<chrono::NaiveDateTime> {
    exchange_times
        .iter()
        .filter_map(|t| {
            let local = local_time(*t);
            if local.is_none() {
                tracing::warn!("往復の時刻 {t} を現地の日時にできない（境目の印が 1 往復ずれるかもしれない）");
            }
            local
        })
        .collect()
}

/// 体の感じ（[body]）
struct Body {
    /// 添える注
    note: Option<String>,
    /// 注に入れたもの（種類・文言・強さ）。返答を鳴らし始めたら伝えたことにする
    picked: Option<(NeedKind, &'static str, f64)>,
    /// 眠気（0〜1。気分の言い方に使う）
    sleepiness: f64,
}

/// いまの体の感じ。何も変えない（返答の依頼のとき picked を body_pending に残す）
fn body_state(cfg: &Config, profile: &Profile, exchange_times: &[f64], pacer: &NeedsPacer) -> Body {
    let none = Body { note: None, picked: None, sleepiness: 0.0 };
    if !cfg.body.enabled {
        return none;
    }
    let wall = now_secs();
    let Some(now) = local_time(wall) else {
        tracing::warn!("いまの時刻を現地の日時にできないので、体の感じの注を入れない");
        return none;
    };
    let (start, _) = conversation_bounds(&local_times(exchange_times), now);
    let needs = current_needs(now, start, &cfg.body.schedule());
    let picked = pacer.pick(&needs, wall);
    let sleepiness = needs.iter().find(|n| n.kind == NeedKind::Sleepy).map_or(0.0, |n| n.strength);
    let name = if profile.ai_name.is_empty() { "自分" } else { profile.ai_name.as_str() };
    Body {
        note: Some(body_note(name, picked, &needs)).filter(|n| !n.is_empty()),
        picked: picked.map(|n| (n.kind, n.line, n.strength)),
        sleepiness,
    }
}

/// 内面の注での自分と相手の呼び方
fn psyche_names(profile: &Profile) -> (&str, &str) {
    let me = if profile.ai_name.is_empty() { "あなた" } else { profile.ai_name.as_str() };
    let you = [&profile.user_call, &profile.user_name].into_iter().find(|s| !s.is_empty()).map_or("相手", |s| s.as_str());
    (me, you)
}

/// 内面の注のうち変わらない部分（[talk] mood。見出し・距離感・話し方の実例）。相手の発言に左右されず副作用も無いので、前置き（安定の注）に入れる。
/// 気分・笑いや冗談の行・好み・思い出は、相手の発言で動くので変わる注（psyche_line）に残す
fn stable_psyche_note(cfg: &Config, profile: &Profile, psyche: &Psyche) -> String {
    if !cfg.talk.mood {
        return String::new();
    }
    let (me, you) = psyche_names(profile);
    psyche.stable_note(me, you)
}

/// いまの内面の注のうち変わる部分（[talk] mood）。添えた思い出を思い出したことにして保存する（返答の依頼だけ。先読みの前置きには入れない）
fn psyche_line(c: &mut Ctx, query: &str, sleepiness: f64) -> Option<String> {
    if !c.cfg.talk.mood {
        return None;
    }
    let (me, you) = psyche_names(&c.profile);
    let note = c.psyche.note(me, you, query, sleepiness, now_secs(), true);
    if let Some(j) = &c.journal {
        // 聞いた瞬間の反応（perceive）と、思い出したことをまとめて書く
        j.save_psyche(&c.psyche);
    }
    Some(note)
}

/// 相手の発言を聞いた瞬間の心の動き（[talk] mood）。相手が笑った・喜んだら、直前の自分の返答を話し方の実例に取っておく。
/// 保存は、このすぐ後の返答の依頼（psyche_line）でまとめてする
fn perceive(c: &mut Ctx, turn: u64, merged_from: Option<u64>, text: &str) {
    if !c.cfg.talk.mood {
        return;
    }
    let now = now_secs();
    let events = c.psyche.perceive(text, &c.profile.ai_name, turn, merged_from, now);
    if !events.is_empty() {
        tracing::info!("気持ちが動いた: {events:?}・{}", c.psyche.summary());
    }
    if let Some(liked) = positive_reaction(&events)
        && let Some(last) = c.history.last().filter(|m| m.role == Role::Assistant)
        && (!c.cfg.talk.persona_guard || good_example(&last.content, &c.profile))
        && c.psyche.keep_line(&last.content, liked, now)
    {
        tracing::info!("喜ばれた返答を話し方の実例に取っておいた（{liked:?}）");
    }
}

/// 天気（[weather]）。使うなら、重みを読み込んでいる間に最初の天気を取り始める
fn weather_source(cfg: &Config, emit: &mut dyn FnMut(TalkEvent)) -> Option<WeatherSource> {
    let (lat, lon) = match cfg.weather.coords() {
        Ok(c) => c?,
        Err(e) => {
            emit(TalkEvent::Warning(format!("天気は添えない: {e:#}")));
            return None;
        }
    };
    let w = WeatherSource::new(lat, lon, &cfg.weather.place);
    w.note(now_secs());
    Some(w)
}

/// 読み上げる前に、一人称の言い間違いを直す（直した文と数。[talk] persona_guard）
fn guard_person(cfg: &Config, profile: &Profile, text: String) -> (String, usize) {
    if !cfg.talk.persona_guard {
        return (text, 0);
    }
    fix_first_person(&text, &profile.first_person)
}

/// 返答がキャラの話し方からずれていたら、次の 1 回だけ添える注意を返す（モデルごとの癖はログに残す）
/// 相手と違う呼び方をしていたら、その注も足す（[talk] mirror_words。#105 Stage 4）
fn style_note_for(cfg: &Config, profile: &Profile, journal: Option<&Journal>, reply: &str, fixed: usize) -> Option<String> {
    let mut notes: Vec<String> = Vec::new();
    if cfg.talk.persona_guard {
        let issues = check_style(reply, profile, true, fixed);
        if !issues.is_empty() {
            tracing::info!("返答がキャラの話し方からずれた（{issues:?}）: {}", reply.chars().take(40).collect::<String>());
            notes.push(correction_note(&issues, profile));
        }
    }
    if cfg.talk.mirror_words
        && let Some(n) = journal.and_then(|j| slip_note(&j.vocab.terms, reply))
    {
        tracing::info!("返答が相手と違う呼び方をした（次の 1 回だけ直す）");
        notes.push(n);
    }
    (!notes.is_empty()).then(|| notes.concat())
}

/// 会話から覚えた語を、文字起こしの語彙の後ろに足す（[stt] learn_hotwords。手書きの語彙が "" なら足さない）
fn add_learned_hotwords(cfg: &Config, journal: Option<&Journal>, base: String) -> String {
    let explicitly_empty = cfg.stt.hotwords.as_deref().is_some_and(|h| h.trim().is_empty());
    let Some(j) = journal.filter(|_| cfg.stt.learn_hotwords && !explicitly_empty) else { return base };
    match j.store.learned_hotwords(&j.voice, LEARNED_MAX) {
        Ok(learned) => {
            let (all, added) = with_learned(&base, &learned);
            if !added.is_empty() {
                tracing::info!("覚えた語を文字起こしの語彙に足した: {} 語", added.len());
            }
            all
        }
        Err(e) => {
            tracing::warn!("覚えた語を読めない（語彙は足さない）: {e:#}");
            base
        }
    }
}

/// 前のやりとりから空いたことの注（[talk] time_sense。空いていなければ空）。返事をする時刻で決まるので、依頼のときに作る
fn pause_note(c: &Ctx) -> Option<String> {
    let now = local_time(now_secs()).filter(|_| c.cfg.talk.time_sense)?;
    let (_, pause) = timeline_notes(&local_times(&c.exchange_times), now);
    Some(pause).filter(|n| !n.is_empty())
}

/// 返答の依頼のメッセージ: 前置き（先読みしたものが使えれば、そのまま）＋ 相手の発言に左右される注と発言。
/// 注の副作用（体の感じを body_pending に残す・思い出して保存する・一度きりの注を使い切る）は、ここ（本物の依頼）でだけ起きる。
/// extra: この依頼だけに付ける注
fn messages_for(c: &mut Ctx, user_text: &str, extra: &[String]) -> Vec<Message> {
    let wall = now_secs();
    let problem = prefix_problem(c, wall);
    // 取り出して使う（以降 c を自由に使うため。終わりに戻す）
    let old = c.prefix.take();
    let prefix = reuse_or_rebuild(old, problem.as_deref(), || make_prefix(c));
    let reused = match (&problem, prefix.prefill_sent, prefix.prefill_done) {
        (Some(why), _, _) => format!("作り直した（{why}）"),
        (None, false, _) => "先読みはしていない前置き".to_string(),
        (None, true, Some(true)) => "先読みと同じ前置き（先読み済み）".to_string(),
        (None, true, Some(false)) => "先読みと同じ前置き（先読みは未完了）".to_string(),
        (None, true, None) => "先読みと同じ前置き（先読みはまだ終わっていない）".to_string(),
    };
    // 体の感じは前置きに入れたもの（本物の依頼になったので、鳴らし始めたら伝えたことにする）
    c.body_pending = prefix.body_picked.map(|(kind, _, _)| kind);
    if let Some((_, line, strength)) = prefix.body_picked {
        tracing::debug!("体の感じを添えた: {line}（{strength:.2}）");
    }
    let sleepiness = body_state(c.cfg, &c.profile, &c.exchange_times, &c.body_pacer).sleepiness;
    let mut volatile: Vec<String> = pause_note(c).into_iter().collect();
    volatile.extend(psyche_line(c, user_text, sleepiness));
    volatile.extend(c.note.take());
    volatile.extend(c.style_note.take());
    if c.cfg.talk.mirror_words && !is_stage_mark(user_text) {
        volatile.extend(c.journal.as_ref().and_then(|j| vocabulary_note(&j.vocab, user_text)));
    }
    volatile.extend(extra.iter().cloned());
    let wait = Duration::from_millis(c.cfg.memory.recall_wait_ms);
    let in_window = window_exchanges(&c.history, &c.cfg.memory);
    let recalled = c.recall.as_mut().filter(|_| !is_stage_mark(user_text)).and_then(|r| r.wait(user_text, in_window, wait));
    let (messages, volatile_chars, recalled_facts) = request_messages(&prefix, &c.profile, &c.memory, &c.prompt, user_text, &LocalTime::now(), &volatile, recalled.as_ref());
    if let Some(j) = &mut c.journal {
        // 返答を保存したときに強める（取り消された依頼の分は、次の依頼で置き換わる）
        j.recalled_facts = Some((user_text.to_string(), recalled_facts));
    }
    tracing::info!("返答の前置き: {reused}");
    tracing::info!("注の文字数: 安定 {}・変わる {volatile_chars}", prefix.stable_chars);
    c.prefix = Some(prefix);
    messages
}

/// これより低い確率の語だけを聞き返しの注に入れる。koewa-suite の会話の録音 523 発話（幻覚を除く）で、
/// 0.1 未満の語は 15 語中 12 語が本当に聞き違いだった（0.3 未満まで広げると 65 語中 33 語）。0.1〜0.3 の語はログにだけ出す
const ASK_BACK_MAX_PROB: f64 = 0.1;

/// あいまいな語があった発話（言い直しを見分けるため）
#[derive(Debug, Clone)]
struct HeardUnsure {
    at: f64,
    text: String,
    words: Vec<String>,
}

/// この秒数のうちに、あいまいな語のある似た発話が続いたら言い直しとみなす
const REPEAT_WINDOW_SEC: f64 = 30.0;
/// 言い直しとみなす似かたの下限（あいまいな語と記号を除いた文字の 2 字組の Dice 係数）
const REPEAT_MIN_SIMILARITY: f64 = 0.3;
/// 比べる 2 字組がこれより少ない発話は、たまたま似て見えやすいので言い直しとみなさない
const REPEAT_MIN_BIGRAMS: usize = 3;

/// あいまいな語と記号を除いた文字の 2 字組
fn bigrams_without(text: &str, words: &[String]) -> std::collections::HashSet<(char, char)> {
    let mut t = text.to_string();
    for w in words {
        t = t.replace(w.as_str(), " ");
    }
    let chars: Vec<char> = t.chars().map(|c| if c.is_alphanumeric() { c } else { ' ' }).collect();
    chars.windows(2).filter(|w| w[0] != ' ' && w[1] != ' ').map(|w| (w[0], w[1])).collect()
}

/// あいまいな語のある発話が、少し前のあいまいな発話の言い直しらしいか。
/// 「晩ご飯どうすんの?」が「日本語は」「マンゴーハン」「パンごはん」と 4 回聞き違えられ（確率 0.14〜0.22。聞き返しの基準 0.1 に届かない）、
/// 16 秒返事が無かった（2026-12-05 の会話）。聞き違えた語は毎回違うので、語でなく残りの部分の似かたで見る
fn repeats_unsure(prev: Option<&HeardUnsure>, now: f64, text: &str, unsure: &[Uncertain]) -> bool {
    let Some(prev) = prev else { return false };
    if unsure.is_empty() || now - prev.at > REPEAT_WINDOW_SEC {
        return false;
    }
    let words: Vec<String> = unsure.iter().map(|u| u.word.clone()).collect();
    let (a, b) = (bigrams_without(&prev.text, &prev.words), bigrams_without(text, &words));
    if a.len() < REPEAT_MIN_BIGRAMS && b.len() < REPEAT_MIN_BIGRAMS {
        // どちらも、ほぼ聞き違えた語だけの発話（「モーネギャッター、モーネギャッター」×2。2026-12-06 の会話）は、語どうしが重なれば言い直し
        return prev.words.iter().any(|p| words.iter().any(|w| overlaps(p, w)));
    }
    if a.len() < REPEAT_MIN_BIGRAMS || b.len() < REPEAT_MIN_BIGRAMS {
        return false;
    }
    let dice = 2.0 * a.intersection(&b).count() as f64 / (a.len() + b.len()) as f64;
    dice >= REPEAT_MIN_SIMILARITY
}

/// あいまいな語のうち、使う文字起こしに残っているもの（末尾の幻覚を削った所の語は除く）
fn unsure_words(text: &str, uncertain: &[Uncertain]) -> Vec<Uncertain> {
    uncertain.iter().filter(|u| text.contains(u.word.as_str())).cloned().collect()
}

/// 聞き取りがあいまいな語を伝え、話に合わなければ聞き返してもらう注（無ければ空）。
/// EarFun の会話（2026-11-29）で、画面から離れて話すと「あいづち」が「合図地」「愛知」になり、そのまま話を進めていた
/// 言い直し（repeated）なら、0.3 未満の語まで伝え、聞き取れていないかもしれないと添える
fn ask_back_note(unsure: &[Uncertain], repeated: bool) -> String {
    let max_prob = if repeated { UNCERTAIN_TOKEN_PROB } else { ASK_BACK_MAX_PROB };
    let unsure: Vec<&Uncertain> = unsure.iter().filter(|u| u.prob < max_prob).collect();
    let Some(first) = unsure.first() else { return String::new() };
    let words: String = unsure.iter().map(|u| format!("「{}」", u.word)).collect();
    let again = if repeated { "相手は同じことを言い直しているらしく、前もうまく聞き取れていなかったかもしれない。" } else { "" };
    format!(
        "相手の言葉のうち{words}は聞き取りがあいまいだった（聞き違いかもしれない）。{again}話の流れに合っていればそのまま答える。合わない・意味が通らないなら、それらしく解釈して話を進めず、「{}って言った？」のように短く聞き返す。（このような説明や括弧書きを返答に書かないこと）",
        first.word
    )
}

/// 声の様子の注（[talk] voice_cues）。測った値と基準はログに残す（実機で閾値を見直すため）。
fn voice_note_for(c: &mut Ctx, turn: u64, merged_from: Option<u64>, suspect: bool, text: &str) -> Option<String> {
    let (id, pieces) = c.voice_audio.take()?;
    // 割り込みのターンと回り込みを疑うターンは、声が普段と違う（回り込み除去後の音）ので測らず、基準にも入れない
    if id != turn || suspect {
        return None;
    }
    let started = Instant::now();
    let parts: Vec<Piece> = pieces.iter().map(|(audio, gap_before)| Piece { audio, gap_before: *gap_before }).collect();
    let total_sec: f64 = parts.iter().map(|p| p.audio.len() as f64).sum::<f64>() / f64::from(c.voice_rate);
    let Some(features) = analyze(&parts, c.voice_rate, text) else {
        tracing::info!("声の様子: 声のある長さが足りないので測らない（{total_sec:.1} 秒の音）");
        return None;
    };
    let cue = c.voice_cues.observe(turn, merged_from, features);
    tracing::info!("{}（{:.0} ms）", cue.log, started.elapsed().as_secs_f64() * 1e3);
    cue.note
}

/// 確定した文字起こし: 幻覚なら捨て、使えるなら返答を頼む
fn final_transcript(c: &mut Ctx, turn: u64, text: &str, confidence: f64, uncertain: &[Uncertain], audio_sec: f64, emit: &mut dyn FnMut(TalkEvent)) -> Result<()> {
    let now = c.now();
    if !c.mgr.is_current_turn(turn) || c.mgr.state != TurnState::Committed {
        return Ok(());
    }
    // 末尾に付け足された幻覚だけを削る（まるごと捨てると、話した長い文まで失う）
    let stripped = strip_trailing_junk(text);
    if let Some(t) = &stripped {
        tracing::info!("文字起こしの末尾の幻覚を削った: 「{text}」→「{t}」");
    }
    let raw = text;
    let text = stripped.as_deref().unwrap_or(text);
    if let Some(reason) = reject_reason(text, confidence, audio_sec, c.cfg.talk.confidence_min)
        .or_else(|| hotword_echo_reason(text, confidence, c.cfg.talk.confidence_min, &c.hotwords))
    {
        emit(TalkEvent::Dropped { text: raw.to_string(), reason });
        if !resume_after_noise(c, now, turn)? {
            c.mgr.drop_turn(now, turn);
        }
        return Ok(());
    }
    // 声だった: 止めた返答は言い直さない
    c.resume = None;
    // 思い出しは先に頼んでおく（ベクトル化の約 12 ms を、返答の依頼を作るまでの処理と重ねる）
    if let Some(r) = &mut c.recall {
        r.begin(text, window_exchanges(&c.history, &c.cfg.memory));
    }
    let suspect = c.mgr.turn.as_ref().is_some_and(|t| t.barged_in || t.started_at <= c.echo_check_until);
    if suspect && sounds_like_reply(text, &c.echo_source) {
        // 割り込みと判定した音が、AI 自身の声の回り込みだった（読み上げはもう止めてある。話し直すとまた回り込むので話し直さない）
        c.mgr.drop_turn(now, turn);
        // 遮ったのは自分の声だった: 履歴を全文に戻し、「途中でやめた」の注も消す
        if let (Some((full, id)), Some(last)) = (c.interrupted_full.take(), c.history.last_mut())
            && last.role == Role::Assistant
        {
            if let Some(j) = &c.journal {
                j.update(id, &full, false);
            }
            last.content = full;
        }
        c.note = None;
        emit(TalkEvent::Dropped { text: text.to_string(), reason: "自分の声の回り込み".into() });
        return Ok(());
    }
    c.interrupted_full = None;
    // 声と分かった、AI が鳴り終えてしばらくしてから始まったターンは本人の声として声紋に足す。
    // 割り込み・回り込みを照合するターン、鳴っている間から続いていたターン（頭の前の録音に AI の声が入る）、言い足しで前の音を引き継いだターンは使わない
    if !suspect
        && let (Some(v), Some(t)) = (&c.voice_check, c.mgr.turn.as_ref())
        && t.id == turn
        && t.merged_from.is_none()
        && t.started_at >= c.playing_until + ENROLL_QUIET_SEC
    {
        v.enroll(t.pieces.concat());
    }
    // 言いかけのまま hold_sec 待っても続きが無かった: 答えずに続きを促す（この依頼だけ。c.note には入れない。
    // 入れると言い足しで生成を捨てたときに戻り、言い切りの続きにも付いてしまう）
    let paused = std::mem::take(&mut c.paused_commit) && c.mgr.completeness(text) == Completeness::Incomplete;
    if paused {
        tracing::info!("言いかけのまま確定した: 続きを促す");
    }
    let merged_from = c.mgr.turn.as_ref().and_then(|t| t.merged_from);
    let Some(generation) = c.mgr.begin_generation(now, turn) else { return Ok(()) };
    perceive(c, turn, merged_from, text);
    emit(TalkEvent::User(text.to_string()));
    c.current.store(generation, Ordering::SeqCst);
    let note = c.note.clone();
    let voice_note = voice_note_for(c, turn, merged_from, suspect, text);
    let unsure = unsure_words(text, uncertain);
    // 言い足し（前の確定に続けて話した）は、前の発話を含むので似て見えるが、言い直しではない
    let repeated = merged_from.is_none() && repeats_unsure(c.last_unsure.as_ref(), c.now(), text, &unsure);
    if !unsure.is_empty() {
        let list: Vec<String> = unsure.iter().map(|u| format!("{}（{:.2}）", u.word, u.prob)).collect();
        let why = if repeated { "。言い直しらしいので、0.30 未満まで聞き返しの注に入れる" } else { "" };
        tracing::info!("聞き取りがあいまいな語: {}{why}", list.join("・"));
    }
    // あいまいな語の無い発話（「え？」「いや違う」）を挟んでも言い直しは続くので、前の記録は消さない（REPEAT_WINDOW_SEC で古くなる）
    if !unsure.is_empty() {
        c.last_unsure = Some(HeardUnsure { at: c.now(), text: text.to_string(), words: unsure.iter().map(|u| u.word.clone()).collect() });
    }
    let extra: Vec<String> = paused
        .then(|| PAUSED_NOTE.to_string())
        .into_iter()
        .chain(voice_note)
        .chain((c.cfg.talk.ask_back && !paused).then(|| ask_back_note(&unsure, repeated)).filter(|n| !n.is_empty()))
        .collect();
    let messages = messages_for(c, text, &extra);
    // 読みかけの先読みを止める（始めの先読みは止めない。返答の依頼はその後ろで待ち、読んだ所を使い回す）
    if !c.warming {
        c.llm.cancel_current();
    }
    // 送れないのは LLM のスレッドが止まったとき（続けられない）
    // 返答を作る間は記憶の整理を止める（並べると返答の生成が遅くなる）
    pause_glean(c);
    c.llm.send(LlmJob::Generate { generation, messages: messages.clone(), split: c.split_head })?;
    c.llm_busy = true;
    let marks = std::mem::take(&mut c.marks);
    c.reply = Some(Reply {
        generation,
        user_text: text.to_string(),
        unsure,
        text: String::new(),
        chunks: Vec::new(),
        emotion_marks: Vec::new(),
        sent: 0,
        enqueued: 0,
        finished: 0,
        in_history: false,
        note,
        exchange: None,
        marks,
        messages,
        raw_head: None,
        head_chunks: 0,
        continue_sent: false,
        complete: false,
        fixed: 0,
        calm: false,
        resumed: None,
    });
    Ok(())
}

fn on_llm(c: &mut Ctx, emit: &mut dyn FnMut(TalkEvent)) -> Result<()> {
    while let Ok(ev) = c.llm.events.try_recv() {
        let now = c.now();
        match ev {
            LlmEvent::Head { generation, text, first_piece, elapsed, tokens } => {
                // 最初の文で止めた（続きを頼むときにまた立てる）
                c.llm_busy = false;
                if c.mgr.is_current(generation) && c.reply.as_ref().is_some_and(|r| r.generation == generation) {
                    on_head(c, now, &text, first_piece, elapsed, tokens)?;
                }
            }
            LlmEvent::Done { generation, text, first_piece, elapsed, tokens } => {
                c.llm_busy = false;
                let current = c.mgr.is_current(generation) && c.reply.as_ref().is_some_and(|r| r.generation == generation);
                if !current {
                    continue;
                }
                if c.reply.as_ref().is_some_and(|r| r.raw_head.is_some()) {
                    on_rest(c, now, &text, tokens, emit)?;
                    continue;
                }
                let user_text = c.reply.as_ref().map(|r| r.user_text.clone()).unwrap_or_default();
                // 感情の印は clean の前段で剥がす（合成・画面・履歴・記憶のどれにも残さない）
                // 「…」は印を剥がす前に減らす（減らした分だけ印の位置がずれないように）
        let marked = extract_marks(&thin_ellipses(&text));
                let (cleaned, fixed) = guard_person(c.cfg, &c.profile, clean_reply(&marked.text));
                let cleaned = vary_opener(c.cfg.talk.own_views, &c.history, &user_text, cleaned);
                if cleaned.is_empty() {
                    emit(TalkEvent::Warning("返答が空だった".into()));
                    c.mgr.finish_generation(now, generation);
                    c.reply = None;
                    continue;
                }
                let lookahead = c.cfg.talk.tts_lookahead.max(1);
                let Some(r) = c.reply.as_mut() else { continue };
                r.complete = true;
                r.marks.llm_done = now;
                r.marks.tokens = tokens;
                r.marks.first = tokens;
                r.marks.llm_first = first_piece.map(|f| now - elapsed.as_secs_f64() + f.as_secs_f64()).or(r.marks.llm_first);
                r.text = cleaned.clone();
                r.emotion_marks = marked.marks;
                // 一文だけの短い返答は一括で読み、「！」の調子をそのまま出す。2 文以上や分けて読むときは「！」を抑える
                let single = is_single_sentence(&cleaned);
                r.chunks = if single && cleaned.chars().count() <= UNSPLIT_MAX_CHARS {
                    vec![PlannedChunk { text: cleaned.clone(), pause: None }]
                } else {
                    plan_known_text_chunks(&cleaned, CHUNK_MAX_CHARS, true)
                };
                r.calm = !single || r.chunks.len() > 1;
                if r.chunks.is_empty() {
                    // 読む文字が無い（記号だけ）
                    emit(TalkEvent::Warning(format!("返答に読む文字が無い: {cleaned:?}")));
                    end_reply(c, now, generation);
                    continue;
                }
                c.history.push(Message::new(Role::User, r.user_text.clone()));
                c.history.push(Message::new(Role::Assistant, cleaned.clone()));
                r.in_history = true;
                r.exchange = c.journal.as_mut().and_then(|j| j.add(&r.user_text, &cleaned, &r.unsure));
                record_exchange_time(&mut c.exchange_times);
                c.style_note = style_note_for(c.cfg, &c.profile, c.journal.as_ref(), &cleaned, fixed);
                emit(TalkEvent::Reply(cleaned));
                while r.sent < r.chunks.len().min(lookahead) {
                    c.gpu.send(GpuJob::Tts { generation, index: r.sent, text: r.spoken(r.sent), duration_scale: chunk_duration_scale(c.cfg, r, r.sent) })?;
                    r.sent += 1;
                }
            }
            LlmEvent::Cancelled { generation } => {
                c.llm_busy = false;
                // 続きを取り消された返答: 鳴らしている最初の文で終える（何も鳴らしていなければ捨てる）
                if c.mgr.is_current(generation) && c.reply.as_ref().is_some_and(|r| r.generation == generation && r.raw_head.is_some()) {
                    finish_with_head(c, now, generation, emit);
                }
            }
            LlmEvent::Prefilled { done, elapsed } => {
                let job = c.prefills.pop_front();
                let warm = job.as_ref().is_some_and(|j| j.warm);
                if warm {
                    c.warming = false;
                }
                if let (Some(j), Some(p)) = (&job, c.prefix.as_mut())
                    && p.id == j.prefix
                {
                    p.prefill_done = Some(done.is_some());
                    // 後ろの依頼に追い越されて頼まなかった先読み（elapsed 0）は、同じ前置きでもう一度頼む（取り消しや失敗はそのまま）
                    if done.is_none() && elapsed.is_zero() {
                        p.prefill_sent = false;
                        p.prefill_done = None;
                    }
                }
                // elapsed 0 は、後ろの依頼に追い越されて頼まなかった先読み（始めの分は、初回が遅い理由になるので出す）
                if warm || !elapsed.is_zero() {
                    tracing::info!("{}", prefill_line(warm, done, elapsed));
                }
            }
            LlmEvent::Gleaned { out, elapsed } => on_gleaned(c, out, elapsed, emit),
            LlmEvent::Checked { out, elapsed } => on_checked(c, out, elapsed, emit),
            LlmEvent::Reflected { out, elapsed } => on_reflected(c, out, elapsed),
            LlmEvent::OwnDayWritten { out, elapsed } => on_own_day(c, out, elapsed),
            LlmEvent::Associated { out, elapsed } => on_concepts(c, out, elapsed),
            LlmEvent::Error { generation, what } => {
                c.llm_busy = false;
                emit(TalkEvent::Warning(format!("返答を作れない: {what}")));
                if let Some(g) = generation
                    && c.mgr.is_current(g)
                {
                    // 最初の文はもう鳴らしている: それで終える
                    finish_with_head(c, now, g, emit);
                }
            }
        }
    }
    Ok(())
}

/// 最初の文のあとが書けなかった: 最初の文が鳴っていればそれで終え、何も無ければ返答を捨てる
fn finish_with_head(c: &mut Ctx, now: f64, generation: u64, emit: &mut dyn FnMut(TalkEvent)) {
    match c.reply.as_mut().filter(|r| r.generation == generation && !r.chunks.is_empty()) {
        Some(r) => {
            if !r.complete {
                r.complete = true;
                c.style_note = style_note_for(c.cfg, &c.profile, c.journal.as_ref(), &r.text, r.fixed);
                emit(TalkEvent::Reply(r.text.clone()));
            }
        }
        None => end_reply(c, now, generation),
    }
}

/// 最初の文が届いた: 合成を頼み、履歴に入れる（続きは合成し終えてから頼む）
fn on_head(c: &mut Ctx, now: f64, text: &str, first_piece: Option<Duration>, elapsed: Duration, tokens: Tokens) -> Result<()> {
    let lookahead = c.cfg.talk.tts_lookahead.max(1);
    let Some(r) = c.reply.as_mut() else { return Ok(()) };
    let generation = r.generation;
    r.raw_head = Some(text.to_string());
    r.marks.first = tokens;
    r.marks.llm_done = now;
    r.marks.llm_first = first_piece.map(|f| now - elapsed.as_secs_f64() + f.as_secs_f64());
    // 感情の印は clean の前段で剥がす（最初の文にも入りうる）
    let marked = extract_marks(&thin_ellipses(text));
    let (cleaned, fixed) = guard_person(c.cfg, &c.profile, clean_reply(&marked.text));
    r.fixed = fixed;
    r.emotion_marks = marked.marks;
    let cleaned = vary_opener(c.cfg.talk.own_views, &c.history, &r.user_text, cleaned);
    // 続きがある（2 文以上になる）ので、「！」を抑えて最後まで同じ調子で読む
    r.calm = true;
    r.chunks = if cleaned.is_empty() { Vec::new() } else { plan_known_text_chunks(&cleaned, CHUNK_MAX_CHARS, true) };
    r.head_chunks = r.chunks.len();
    if r.chunks.is_empty() {
        // 読む文字が無い（記号だけ）: すぐ続きを頼む
        c.llm.send(LlmJob::Continue { generation, messages: std::mem::take(&mut r.messages), head: text.to_string() })?;
        r.continue_sent = true;
        c.llm_busy = true;
        return Ok(());
    }
    tracing::debug!("最初の文で読み始める（{} 文字）", cleaned.chars().count());
    r.text = cleaned.clone();
    c.history.push(Message::new(Role::User, r.user_text.clone()));
    c.history.push(Message::new(Role::Assistant, cleaned.clone()));
    r.in_history = true;
    r.exchange = c.journal.as_mut().and_then(|j| j.add(&r.user_text, &cleaned, &r.unsure));
    record_exchange_time(&mut c.exchange_times);
    while r.sent < r.chunks.len().min(lookahead) {
        c.gpu.send(GpuJob::Tts { generation, index: r.sent, text: r.spoken(r.sent), duration_scale: chunk_duration_scale(c.cfg, r, r.sent) })?;
        r.sent += 1;
    }
    Ok(())
}

/// 最初の文の続きが届いた: 残りを合成に回し、履歴と保存を全文にする
fn on_rest(c: &mut Ctx, now: f64, text: &str, tokens: Tokens, emit: &mut dyn FnMut(TalkEvent)) -> Result<()> {
    let lookahead = c.cfg.talk.tts_lookahead.max(1);
    let Some(r) = c.reply.as_mut() else { return Ok(()) };
    let generation = r.generation;
    let raw_head = r.raw_head.clone().unwrap_or_default();
    // 全体で clean_reply の上限まで
    let room = MAX_REPLY_CHARS.saturating_sub(r.text.chars().count());
    let marked = extract_marks(&thin_ellipses(text.strip_prefix(raw_head.as_str()).unwrap_or(text)));
    // 続きの書き出しの「……」は、最初の文の句点の間と重なる（thin_ellipses は句読点に接するものだけ外す）
    let rest: String = clean_reply(&marked.text).trim_start_matches('…').chars().take(room).collect();
    let (mut rest, fixed) = guard_person(c.cfg, &c.profile, rest);
    // 続きの印は、最初の文の後ろにずらして足す（位置は最初の文の文字数ぶん。clean で消えた分はずれる近似）
    let offset = r.text.chars().count();
    r.emotion_marks.extend(marked.marks.iter().map(|m| EmotionMark { start: m.start + offset, end: m.end + offset, ..*m }));
    r.fixed += fixed;
    if r.text.is_empty() {
        // 最初の文に読む文字が無かった: 続きが返事の書き出し
        rest = vary_opener(c.cfg.talk.own_views, &c.history, &r.user_text, rest);
    }
    r.complete = true;
    r.marks.tokens = tokens;
    let full = format!("{}{rest}", r.text);
    if !rest.is_empty() {
        r.chunks.extend(plan_known_text_chunks(&rest, CHUNK_MAX_CHARS, r.chunks.is_empty()));
    }
    if full.is_empty() {
        emit(TalkEvent::Warning("返答が空だった".into()));
        end_reply(c, now, generation);
        return Ok(());
    }
    if r.in_history {
        if let Some(last) = c.history.last_mut() {
            last.content = full.clone();
        }
        if let Some(j) = &c.journal {
            j.update(r.exchange, &full, false);
        }
    } else {
        c.history.push(Message::new(Role::User, r.user_text.clone()));
        c.history.push(Message::new(Role::Assistant, full.clone()));
        r.in_history = true;
        r.exchange = c.journal.as_mut().and_then(|j| j.add(&r.user_text, &full, &r.unsure));
        record_exchange_time(&mut c.exchange_times);
    }
    r.text = full.clone();
    c.style_note = style_note_for(c.cfg, &c.profile, c.journal.as_ref(), &full, r.fixed);
    emit(TalkEvent::Reply(full));
    let m = &r.marks;
    emit(TalkEvent::Timing(format!(
        "返答を書き終えるまで {:.2} 秒・トークン 依頼 {}（使い回し {}）・続き {}",
        now - m.stt_done,
        m.tokens.prompt,
        m.tokens.cached,
        m.tokens.eval
    )));
    while r.sent < r.chunks.len() && r.sent < r.enqueued + lookahead {
        c.gpu.send(GpuJob::Tts { generation, index: r.sent, text: r.spoken(r.sent), duration_scale: chunk_duration_scale(c.cfg, r, r.sent) })?;
        r.sent += 1;
    }
    Ok(())
}

fn on_tts(c: &mut Ctx, generation: u64, index: usize, samples: &[f32], rate: u32, emit: &mut dyn FnMut(TalkEvent)) -> Result<()> {
    let now = c.now();
    let lookahead = c.cfg.talk.tts_lookahead.max(1);
    if !c.mgr.is_current(generation) || !c.reply.as_ref().is_some_and(|r| r.generation == generation) {
        return Ok(());
    }
    let leveled;
    let samples = if c.cfg.audio.level_voice {
        let mut s = samples.to_vec();
        let l = level::level(&mut s, rate);
        tracing::debug!("声の大きさ（{index} 番目）: {:?} dBFS → {:+.1} dB", l.before_db, l.gain_db);
        leveled = s;
        &leveled[..]
    } else {
        samples
    };
    if let Err(e) = c.player.enqueue(generation * CHUNK_ID_BASE + index as u64, samples, rate) {
        emit(TalkEvent::Warning(format!("再生できない: {e:#}")));
        end_reply(c, now, generation);
        return Ok(());
    }
    let Some(r) = c.reply.as_mut() else { return Ok(()) };
    // かたまりの間の無音は、talk スレッドで待たずに Player のキューへ 1 クリップとして積む
    // （割り込みの Player::stop で間ごと即座に消える。参照信号にも無音としてそのまま流れるので、回り込みの除去にも正しい）
    let pause_ms = chunk_pause_ms(c.cfg, r, index);
    if pause_ms > 0 {
        let silence = vec![0.0f32; (rate as u64 * pause_ms as u64 / 1000) as usize];
        if let Err(e) = c.player.enqueue(SILENCE_CLIP_ID, &silence, rate) {
            tracing::warn!("間の無音を積めない: {e:#}");
        }
    }
    r.enqueued += 1;
    // 取り消し・空の返答・失敗のときは数えない（鳴らし始めたときだけ）
    if let Some(kind) = c.body_pending.take() {
        tracing::info!("体の感じを伝えた: {kind:?}");
        c.body_pacer.told(kind, now_secs());
    }
    // 最初の文を合成し終えたら、続きを書かせる（合成と生成を同時にしない）
    if let Some(head) = r.raw_head.clone().filter(|_| !r.continue_sent && r.enqueued >= r.head_chunks) {
        c.llm.send(LlmJob::Continue { generation, messages: std::mem::take(&mut r.messages), head })?;
        r.continue_sent = true;
        c.llm_busy = true;
    }
    if r.resumed.is_some() {
        if r.resumed == Some(index) {
            c.mgr.begin_speaking(now, generation);
        }
    } else if index == 0 {
        r.marks.first_tts = now;
        r.marks.first_audio = now;
        c.mgr.begin_speaking(now, generation);
        let m = &r.marks;
        let llm_first = m.llm_first.map(|f| format!("（最初の断片 {:.2}）", f - m.stt_done)).unwrap_or_default();
        let tokens = if r.raw_head.is_some() {
            format!("・最初の文で読み始めた（読み直し {}・使い回し {}。返答のトークンは書き終えたときに）", m.first.prompt, m.first.cached)
        } else {
            format!("・トークン 依頼 {}（使い回し {}）・返答 {}", m.tokens.prompt, m.tokens.cached, m.tokens.eval)
        };
        emit(TalkEvent::Timing(format!(
            "話し終わり→確定 {:.2} 秒・文字起こし {:.2}・返答 {:.2}{llm_first}・合成 {:.2}・最初の音を渡すまで {:.2} 秒（デバイスの遅延 {} ms は含まない）{tokens}",
            m.commit - m.speech_end,
            m.stt_done - m.commit,
            m.llm_done - m.stt_done,
            m.first_tts - m.llm_done,
            m.first_audio - m.speech_end,
            c.player.reported_latency().as_millis(),
        )));
    }
    // 1 つ合成できたら、次のかたまりを頼む（先に lookahead 個まで）
    if r.sent < r.chunks.len() && r.sent < r.enqueued + lookahead {
        c.gpu.send(GpuJob::Tts { generation, index: r.sent, text: r.spoken(r.sent), duration_scale: chunk_duration_scale(c.cfg, r, r.sent) })?;
        r.sent += 1;
    }
    Ok(())
}

/// 鳴らし始め（since）から onset 秒たって、回り込みがマイクに届きうるか
fn echo_arrived(since: Option<f64>, now: f64, onset: f64) -> bool {
    since.is_some_and(|t| now >= t + onset)
}

/// numpy.percentile（線形補間）
fn percentile(v: &VecDeque<f64>, p: f64) -> f64 {
    let mut s: Vec<f64> = v.iter().copied().collect();
    s.sort_by(f64::total_cmp);
    if s.is_empty() {
        return f64::NEG_INFINITY;
    }
    let pos = p / 100.0 * (s.len() - 1) as f64;
    let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
    s[lo] + (s[hi] - s[lo]) * (pos - lo as f64)
}

/// 笑いの書き出しを続けて使わない間隔（直前の返事の数）
const LAUGH_SPACING: usize = 3;

/// 返事の書き出しを変える（own_views。たまになら残す）
/// - 前の返事も決まり文句（「なるほどね、」）で始めていたら、今回の書き出しから除く
/// - 笑い（「あはは、」）は 2 回続けない。相手が笑っていなければ、直前 LAUGH_SPACING 回に 1 回でもあれば除く
///   （EarFun の会話 2026-11-29 で 43 回中 17 回、DB の直近 80 回中 39 回が笑いから入り、面白くない話にも笑っていた）
fn vary_opener(own_views: bool, history: &[Message], user_text: &str, text: String) -> String {
    if !own_views {
        return text;
    }
    let recent: Vec<&str> =
        history.iter().rev().filter(|m| m.role == Role::Assistant && !is_stage_mark(&m.content)).take(LAUGH_SPACING).map(|m| m.content.as_str()).collect();
    if recent.first().is_some_and(|p| starts_generic(p))
        && let Some(rest) = without_generic_opener(&text)
    {
        tracing::debug!("続けて決まり文句で始めていたので、書き出しを除いた");
        return rest.to_string();
    }
    let user_laughed = detect_events(user_text, "").contains(&Event::UserLaugh);
    let laughed_last = recent.first().is_some_and(|p| starts_laugh(p));
    let laughed_lately = recent.iter().any(|p| starts_laugh(p));
    if (laughed_last || (laughed_lately && !user_laughed))
        && let Some(rest) = without_laugh_opener(&text)
    {
        tracing::debug!("笑いから入るのが続くので、書き出しの笑いを除いた");
        return rest.to_string();
    }
    text
}

/// 鳴らし終えたかたまりを数え、全部終わったら返答を終える
fn on_playback(c: &mut Ctx) {
    let done = c.player.finished();
    let now = c.now();
    let Some(r) = c.reply.as_mut() else { return };
    r.finished += done.iter().filter(|&&id| id / CHUNK_ID_BASE == r.generation).count();
    if r.complete && !r.chunks.is_empty() && r.finished >= r.chunks.len() {
        let g = r.generation;
        let n = r.chunks.len();
        c.echo_source = chunks_text(&r.chunks[n.saturating_sub(ECHO_RECENT_CHUNKS)..]);
        c.echo_check_until = now + c.cfg.talk.echo_tail_sec + ECHO_CHECK_AFTER_SEC;
        c.mgr.finish_generation(now, g);
        c.reply = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prefix_for(history: &[Message], times: &[f64], own_views: bool) -> PrefixSnapshot {
        let cfg = Config::parse("[models]\nwhisper_dir = \"w\"\ntts_model = \"m\"\ntts_decoder = \"d\"\ntts_tokenizer_dir = \"t\"\nvoice = \"v\"\n").expect("config");
        let prompt = PromptOptions { own_views, ..PromptOptions::default() };
        let (profile, memory, psyche) = (Profile::default(), Memory::default(), Psyche::default());
        let inputs = PrefixInputs { cfg: &cfg, prompt: &prompt, profile: &profile, memory: &memory, psyche: &psyche, history, exchange_times: times, weather: None, pacer: &NeedsPacer::default(), epoch: 0 };
        build_prefix_snapshot(&inputs, 0, 1_000.0)
    }

    fn history_of(n: usize) -> Vec<Message> {
        (0..n).map(|i| Message::new(if i % 2 == 0 { Role::User } else { Role::Assistant }, format!("発言{i}"))).collect()
    }

    #[test]
    fn prefix_is_reused_until_something_it_read_changes() {
        let history = history_of(4);
        let times = [1.0, 2.0];
        let p = prefix_for(&history, &times, false);
        let same = PrefixKey { history: &history, exchange_times: &times, epoch: 0, head: &p.head, weather: &p.weather, psyche_note: &p.psyche_note };
        assert_eq!(p.problem(&same, 1_000.0 + PREFIX_MAX_AGE_SEC), None, "同じ状態なら、上限ちょうどまで使い回す");
        let longer = history_of(6);
        assert_eq!(p.problem(&PrefixKey { history: &longer, ..same }, 1_000.0).as_deref(), Some("履歴が変わった"));
        let mut edited = history.clone();
        edited[3].content = "途中でやめた".into();
        assert_eq!(p.problem(&PrefixKey { history: &edited, ..same }, 1_000.0).as_deref(), Some("履歴が変わった"), "中身が変わっても作り直す");
        assert_eq!(p.problem(&PrefixKey { exchange_times: &[1.0], ..same }, 1_000.0).as_deref(), Some("履歴が変わった"));
        assert_eq!(p.problem(&PrefixKey { epoch: 1, ..same }, 1_000.0).as_deref(), Some("記憶を入れた"));
        assert_eq!(p.problem(&PrefixKey { head: "自分の一日", ..same }, 1_000.0).as_deref(), Some("自分の一日の注が変わった"));
        assert_eq!(p.problem(&PrefixKey { weather: "雨", ..same }, 1_000.0).as_deref(), Some("天気の注が変わった"));
        assert_eq!(p.problem(&PrefixKey { psyche_note: "別の距離感", ..same }, 1_000.0).as_deref(), Some("内面の注（距離感・話し方の実例）が変わった"));
        assert!(p.problem(&same, 1_000.0 + PREFIX_MAX_AGE_SEC + 60.0).is_some_and(|w| w.starts_with("古い")));
    }

    #[test]
    fn final_request_reuses_the_prefetched_prefix_when_nothing_changed() {
        let history = history_of(8);
        let times = [1.0, 2.0, 3.0, 4.0];
        let p = prefix_for(&history, &times, true);
        let id = p.id;
        let prefix_messages = p.messages.clone();
        assert!(p.stable_chars > 0, "own_views なら書き出しの注が安定の注に入る");
        let psyche_note = p.psyche_note.clone();
        let key = PrefixKey { history: &history, exchange_times: &times, epoch: 0, head: "", weather: "", psyche_note: &psyche_note };
        let problem = p.problem(&key, 1_000.0);
        assert_eq!(problem, None);
        let mut builds = 0;
        let p = reuse_or_rebuild(Some(p), problem.as_deref(), || {
            builds += 1;
            prefix_for(&history, &times, true)
        });
        assert_eq!((builds, p.id), (0, id), "変わっていなければ作り直さない");
        // 変わったら作り直す
        let longer = history_of(10);
        let problem = p.problem(&PrefixKey { history: &longer, ..key }, 1_000.0);
        let rebuilt = reuse_or_rebuild(Some(p), problem.as_deref(), || {
            builds += 1;
            prefix_for(&longer, &times, true)
        });
        assert_eq!(builds, 1);
        assert_ne!(rebuilt.messages, prefix_messages);
    }

    #[test]
    fn stable_psyche_note_is_in_the_prefix_and_follows_the_psyche() {
        let cfg = Config::parse("[models]
whisper_dir = \"w\"
tts_model = \"m\"
tts_decoder = \"d\"
tts_tokenizer_dir = \"t\"
voice = \"v\"
").expect("config");
        let (prompt, profile, memory) = (PromptOptions::default(), Profile::default(), Memory::default());
        let history = history_of(4);
        let build = |psyche: &Psyche| {
            let inputs = PrefixInputs { cfg: &cfg, prompt: &prompt, profile: &profile, memory: &memory, psyche, history: &history, exchange_times: &[1.0, 2.0], weather: None, pacer: &NeedsPacer::default(), epoch: 0 };
            build_prefix_snapshot(&inputs, 0, 1_000.0)
        };
        let mut psyche = Psyche::default();
        let p = build(&psyche);
        assert!(p.psyche_note.contains("との距離感") && p.messages.iter().any(|m| m.content == p.psyche_note), "安定の注に入る");
        assert!(!p.psyche_note.contains("気分"), "気分は変わる注に残す");
        let key = |note: &'static str| PrefixKey { history: &history, exchange_times: &[1.0, 2.0], epoch: 0, head: "", weather: "", psyche_note: note };
        let now = stable_psyche_note(&cfg, &profile, &psyche);
        assert_eq!(p.problem(&key(Box::leak(now.into_boxed_str())), 1_000.0), None);
        // 話し方の実例を取っておくと、安定の注が変わり、前置きは作り直しになる
        assert!(psyche.keep_line("それはずるいよ、もう！", Event::UserLaugh, 1_000.0));
        let changed = stable_psyche_note(&cfg, &profile, &psyche);
        assert_ne!(changed, p.psyche_note);
        assert!(p.problem(&key(Box::leak(changed.into_boxed_str())), 1_000.0).is_some_and(|w| w.contains("内面の注")));
    }

    #[test]
    fn request_starts_with_the_prefix_messages_and_ends_with_the_user_line() {
        let history = history_of(8);
        let p = prefix_for(&history, &[1.0, 2.0, 3.0, 4.0], true);
        let now = LocalTime { year: 2026, month: 12, day: 4, weekday: 4, hour: 9, minute: 7 };
        let (profile, memory, prompt) = (Profile::default(), Memory::default(), PromptOptions { own_views: true, ..PromptOptions::default() });
        for (said, volatile) in [("今日の天気は？", vec!["（遮られた）".to_string()]), ("うん", Vec::new())] {
            let (request, volatile_chars, _) = request_messages(&p, &profile, &memory, &prompt, said, &now, &volatile, None);
            assert_eq!(&request[..p.messages.len()], &p.messages[..]);
            assert_eq!(request.last().map(|m| (m.role, m.content.as_str())), Some((Role::User, said)));
            assert_eq!(request.iter().filter(|m| m.content == "（遮られた）").count(), volatile.len());
            assert!(volatile_chars > 0, "日時の注は毎回入る");
        }
    }

    #[test]
    fn memory_waits_for_a_lasting_quiet() {
        let mut since = None;
        assert!(!quiet_long_enough(&mut since, true, 100.0));
        assert!(!quiet_long_enough(&mut since, true, 100.0 + APPLY_QUIET_SEC - 0.1));
        assert!(!quiet_long_enough(&mut since, false, 108.0), "話し始めたら数え直す");
        assert!(!quiet_long_enough(&mut since, true, 111.0));
        assert!(quiet_long_enough(&mut since, true, 111.0 + APPLY_QUIET_SEC));
    }

    #[test]
    fn head_memory_waits_until_the_window_moves_or_a_long_quiet() {
        assert!(!head_apply_due(false, 30, Some(40), APPLY_QUIET_SEC), "期限の前なら待つ");
        assert!(head_apply_due(true, 20, Some(40), 0.0), "名前が変わったらすぐ");
        assert!(head_apply_due(false, 40, Some(40), 0.0), "整理した往復が窓から出る前に");
        assert!(head_apply_due(false, 20, None, 0.0), "期限が無ければすぐ");
        assert!(head_apply_due(false, 20, Some(40), HEAD_APPLY_QUIET_SEC), "長く静かなら");
        // 履歴 40 メッセージ（20 往復）で 6 往復を整理: 一番古いのは 28 メッセージ目。窓 12 往復なら 50 で入れる
        assert_eq!(head_deadline(40, 6, 12), 28 + 22);
        assert_eq!(head_deadline(4, 6, 12), 22, "前の会話の往復を含むと早めに");
    }

    #[test]
    fn recall_skips_exactly_the_exchanges_in_the_window() {
        let history: Vec<Message> = (0..20).flat_map(|i| [Message::new(Role::User, format!("u{i}")), Message::new(Role::Assistant, format!("a{i}"))]).collect();
        let m = |turns, step| crate::config::MemoryConfig { history_turns: turns, history_step: step, ..Default::default() };
        // 20 往復・窓 12（4 ずつ縮める）: 窓は 12 + (20 - 12) % 4 = 12 往復。13〜20 往復前は思い出しの対象
        assert_eq!(window_exchanges(&history, &m(12, 4)), 12);
        assert_eq!(window_exchanges(&history[..30], &m(12, 4)), 15, "縮める前は伸びた分も窓の中");
        assert_eq!(window_exchanges(&history, &m(6, 2)), 6);
        assert_eq!(window_exchanges(&history[..6], &m(12, 4)), 3, "窓より短い履歴は全部");
        let mut marked = history[..6].to_vec();
        marked.push(Message::new(Role::User, "（相手はしばらく黙っています）"));
        assert_eq!(window_exchanges(&marked, &m(12, 4)), 3, "場面の印は往復に数えない");
        let m = |summary: &str, fact: &str| Memory { summary: summary.into(), facts: vec![fact.into()], ..Memory::default() };
        assert!(same_head_memory(&m("あらすじ", "a"), &m("あらすじ", "b")), "facts は前置きに入らない");
        assert!(!same_head_memory(&m("あらすじ", "a"), &m("あらすじ。続き", "a")));
    }

    #[test]
    fn unsure_words_become_an_ask_back_note() {
        let u = |w: &str, p: f64| Uncertain { word: w.into(), prob: p };
        let found = [u("合図地", 0.05), u("難", 0.2), u("ご視聴", 0.02)];
        // 末尾の幻覚を削った所の語は伝えない
        let unsure = unsure_words("合図地って難しいよね", &found);
        assert_eq!(unsure, vec![u("合図地", 0.05), u("難", 0.2)]);
        // 0.1 以上の語はログだけ
        let note = ask_back_note(&unsure, false);
        assert!(note.contains("「合図地」は聞き取りがあいまい") && note.contains("「合図地って言った？」") && !note.contains("「難」"), "{note}");
        assert!(ask_back_note(&[u("難", 0.2)], false).is_empty() && ask_back_note(&[], false).is_empty());
        // 言い直しなら 0.3 未満まで伝える
        let note = ask_back_note(&[u("難", 0.2)], true);
        assert!(note.contains("「難」") && note.contains("言い直している"), "{note}");
        assert!(ask_back_note(&[u("難", 0.35)], true).is_empty());
    }

    #[test]
    fn a_similar_unsure_utterance_soon_after_is_a_repeat() {
        let u = |w: &str, p: f64| Uncertain { word: w.into(), prob: p };
        let heard = |at: f64, text: &str, w: &str| HeardUnsure { at, text: text.into(), words: vec![w.into()] };
        // 2026-12-05 の会話: 聞き違えた語は毎回違うが、残りが似ている
        let prev = heard(0.0, "日本語はどうすんの?", "日本語は");
        assert!(repeats_unsure(Some(&prev), 6.0, "マンゴーハンはどうするの?", &[u("マンゴーハン", 0.14)]));
        let prev = heard(0.0, "マンゴーハンはどうするの?", "マンゴーハン");
        assert!(repeats_unsure(Some(&prev), 5.0, "パンごはんどうすんの?", &[u("パン", 0.15)]));
        // 時間が空いた・別の話・今回はあいまいな語が無い・前が無い
        assert!(!repeats_unsure(Some(&prev), 60.0, "パンごはんどうすんの?", &[u("パン", 0.15)]));
        assert!(!repeats_unsure(Some(&prev), 5.0, "明日の天気は晴れらしいよ", &[u("晴れ", 0.2)]));
        assert!(!repeats_unsure(Some(&prev), 5.0, "パンごはんどうすんの?", &[]));
        assert!(!repeats_unsure(None, 5.0, "パンごはんどうすんの?", &[u("パン", 0.15)]));
        // ほぼ語だけの発話は、語が重なれば言い直し
        let prev = heard(0.0, "モーネギャッター、モーネギャッター", "モーネギャッター");
        assert!(repeats_unsure(Some(&prev), 3.0, "モーネギャッター モーネギャッター", &[u("モーネギャッター", 0.14)]));
        assert!(!repeats_unsure(Some(&prev), 3.0, "トマト", &[u("トマト", 0.2)]));
        // 片方だけ短いなら、語が重なっても言い直しとみなさない
        assert!(!repeats_unsure(Some(&prev), 3.0, "モーネギャッターが動けるようになったらすごいね", &[u("モーネギャッター", 0.2)]));
    }

    #[test]
    fn laugh_openers_do_not_repeat() {
        let hist = |replies: &[&str]| -> Vec<Message> {
            replies.iter().flat_map(|r| [Message::new(Role::User, "話"), Message::new(Role::Assistant, *r)]).collect()
        };
        let reply = || "あはは、開発の合間に漫画！".to_string();
        assert_eq!(vary_opener(true, &hist(&["うん、いいね。"]), "漫画読んでた", reply()), "あはは、開発の合間に漫画！", "しばらく笑っていなければ残す");
        assert_eq!(vary_opener(true, &hist(&["あはは、まただ！"]), "漫画読んでたｗｗ", reply()), "開発の合間に漫画！", "相手が笑っていても 2 回続けない");
        let two_ago = hist(&["ふふっ、そうかも。", "うん、いいね。"]);
        assert_eq!(vary_opener(true, &two_ago, "漫画読んでた", reply()), "開発の合間に漫画！", "少し前に笑ったばかり");
        assert_eq!(vary_opener(true, &two_ago, "漫画読んでたんだけど、あはは", reply()), "あはは、開発の合間に漫画！", "相手が笑ったら笑ってよい");
        assert_eq!(vary_opener(false, &hist(&["あはは、まただ！"]), "", reply()), "あはは、開発の合間に漫画！", "own_views が無ければ変えない");
        assert_eq!(vary_opener(true, &hist(&["あはは、まただ！"]), "", "あはは！".into()), "あはは！", "笑いだけの返事は残す");
        assert_eq!(vary_opener(true, &hist(&["なるほどね、そっか。"]), "", "なるほど、相手の気持ちのことかな。".into()), "相手の気持ちのことかな。");
    }

    #[test]
    fn echo_is_not_expected_before_it_can_reach_the_mic() {
        assert!(!echo_arrived(None, 10.0, 0.0), "鳴っていない");
        assert!(echo_arrived(Some(10.0), 10.0, 0.0), "ヘッドホン: すぐ");
        assert!(!echo_arrived(Some(10.0), 10.3, 0.35), "Bluetooth: まだ届いていない");
        assert!(echo_arrived(Some(10.0), 10.35, 0.35));
    }

    #[test]
    fn auto_plays_backchannels_only_on_headphones() {
        assert!(looks_like_headphones("ヘッドホン (EarFun Air Pro 4+)") && looks_like_headphones("Headset Earphone (USB)"));
        assert!(!looks_like_headphones("スピーカー (Soundcore 3)") && !looks_like_headphones("CABLE Input (VB-Audio Virtual Cable)"));
        let plays = |mode, name| Backchannel::new(mode, name).map(|b| b.plays);
        assert_eq!(plays(BackchannelMode::Auto, "ヘッドホン (EarFun Air Pro 4+)"), Some(true));
        assert_eq!(plays(BackchannelMode::Auto, "スピーカー (Soundcore 3)"), Some(false), "スピーカーは記録だけ");
        assert_eq!(plays(BackchannelMode::On, "スピーカー (Soundcore 3)"), Some(true));
        assert_eq!(plays(BackchannelMode::Off, "ヘッドホン (EarFun Air Pro 4+)"), None);
    }

    #[test]
    fn clips_take_turns_within_a_kind() {
        let mut b = Backchannel::new(BackchannelMode::On, "x").unwrap();
        assert!(b.take_clip(BackchannelKind::AckShort).is_none(), "まだ用意していない");
        b.clips.insert(BackchannelKind::AckShort, vec![(vec![0.1], 48_000, "うん".into()), (vec![0.2], 48_000, "うんうん".into())]);
        let said: Vec<String> = (0..3).filter_map(|_| b.take_clip(BackchannelKind::AckShort)).map(|c| c.2).collect();
        assert_eq!(said, ["うん", "うんうん", "うん"]);
    }
}
