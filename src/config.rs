//! 設定ファイル（TOML。exe の隣の koewa.toml など）。書いていない項目は既定値になる。
//! 重みのある場所は環境ごとに違うので、パスは必ず設定ファイルに書く（koewa.example.toml が見本）。
//! 相対パスは設定ファイルのあるフォルダから読む（起動したフォルダには依らない）。

use crate::llm::prompt::Profile;
use anyhow::{Context, Result};
use serde::Deserialize;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub models: ModelPaths,
    #[serde(default)]
    pub llm: LlmConfig,
    #[serde(default)]
    pub audio: AudioConfig,
    #[serde(default)]
    pub talk: TalkConfig,
    #[serde(default)]
    pub profile: ProfileConfig,
    #[serde(default)]
    pub storage: StorageConfig,
    #[serde(default)]
    pub body: BodyConfig,
    #[serde(default)]
    pub weather: WeatherConfig,
    #[serde(default)]
    pub stt: SttConfig,
    #[serde(default)]
    pub memory: MemoryConfig,
    /// 設定ファイルのあるフォルダ（保存のフォルダの相対パスはここから。load で入れる）
    #[serde(skip)]
    pub base_dir: PathBuf,
}

/// 重みとトークナイザの場所
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelPaths {
    /// HF 形式の whisper のフォルダ（config.json・model.safetensors・tokenizer.json）
    pub whisper_dir: PathBuf,
    /// Irodori-TTS の model.safetensors
    pub tts_model: PathBuf,
    /// DACVAE のデコーダ（tools/convert_dacvae.py で weights.pth から変換したもの）
    pub tts_decoder: PathBuf,
    /// llm-jp-3-150m のトークナイザのフォルダ
    pub tts_tokenizer_dir: PathBuf,
    /// 声（examples/make_voice.rs で参照音声から作る *.speaker.safetensors）
    pub voice: PathBuf,
    /// 記憶のベクトル化のモデル（cl-nagoya/ruri-v3-30m のフォルダ: config.json・tokenizer.json・model.safetensors）。
    /// [memory] retrieval = "vector" のときだけ使う。CPU で動かす（GPU には載せない）
    #[serde(default)]
    pub embedding_dir: Option<PathBuf>,
    /// 声紋のモデル（Wespeaker/wespeaker-voxceleb-resnet34-LM の voxceleb_resnet34_LM.onnx）。
    /// スピーカーでの割り込みを、本人の声のときだけ確定するのに使う（[talk] voiceprint）。CPU で動かす
    #[serde(default)]
    pub speaker_model: Option<PathBuf>,
}

/// 記憶の思い出し方（#105）
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Retrieval {
    /// 2 文字の組の一致（従来どおり。select_facts）
    #[default]
    Bigram,
    /// 意味の近さ（CPU のベクトル化。[models] embedding_dir が要る）。昔の往復も思い出す
    Vector,
}

/// 記憶（覚えていることの思い出し方）
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct MemoryConfig {
    pub retrieval: Retrieval,
    /// 思い出して添える昔の往復の上限（vector のとき。facts の枠に数える）
    pub recall_exchanges: usize,
    /// 昔の往復を思い出す類似度（中心化した cos）の下限。ruri-v3-30m で、関係ある記憶は中央値 0.42・上位 1 割 0.58、
    /// 無関係で一番近いものは上位 1 割で 0.47〜0.50 だった（作ったテストセット＋実データ 1,407 往復。#105）
    pub recall_min_score: f64,
    /// 返答を頼むときに、問いのベクトル化を待つ上限（ms）。過ぎたら従来の思い出し方にする
    pub recall_wait_ms: u64,
    /// 概念と関係のネットワークで連想する（vector のときだけ。#105 Stage 2）。会話の合間に LLM で概念を取り出す
    pub associate: bool,
    /// 短期記憶: 依頼に入れる直近の履歴の往復数（#105 Stage 5）。窓の外は思い出し（vector）とあらすじで補う
    pub history_turns: usize,
    /// 窓を超えたら、この往復数だけ伸びるのを待ってまとめて縮める（縮めるたびに履歴を読み直すので、毎回は縮めない）
    pub history_step: usize,
}

impl Default for MemoryConfig {
    fn default() -> Self {
        Self {
            retrieval: Retrieval::Bigram,
            recall_exchanges: 2,
            recall_min_score: 0.5,
            recall_wait_ms: 150,
            associate: false,
            history_turns: crate::llm::prompt::DEFAULT_HISTORY_TURNS,
            history_step: crate::llm::prompt::DEFAULT_HISTORY_STEP,
        }
    }
}

/// history_turns の上限（依頼が長くなりすぎないように）
const MAX_HISTORY_TURNS: usize = 64;

/// recall_wait_ms の上限（返答が遅れすぎないように）
const MAX_RECALL_WAIT_MS: u64 = 1_000;

#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum LlmBackend {
    /// llama-server（Ollama に付いてくるもの）を起動して使う
    #[default]
    Llama,
    Ollama,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct LlmConfig {
    pub backend: LlmBackend,
    /// Ollama のモデル名か .gguf のパス
    pub model: String,
    /// llama-server のポート
    pub port: u16,
    pub ollama_url: String,
    /// 返答のトークンの上限（koewa-suite の TALK_MAX_TOKENS）
    pub max_tokens: u32,
    /// llama-server の exe（空なら Ollama に付いてくるもの）
    pub llama_server_exe: Option<PathBuf>,
    /// MoE の専門家を CPU に置く層の数（空なら全部）。12 GB の GPU なら 24 で速くなる（README を参照）
    pub cpu_moe_layers: Option<u32>,
}

impl Default for LlmConfig {
    fn default() -> Self {
        Self {
            backend: LlmBackend::Llama,
            model: "gemma4:26b-a4b-it-qat".into(),
            port: crate::llm::llama::DEFAULT_LLAMA_PORT,
            ollama_url: crate::llm::ollama::DEFAULT_OLLAMA_URL.into(),
            max_tokens: crate::llm::chat::DEFAULT_MAX_TOKENS,
            llama_server_exe: None,
            cpu_moe_layers: None,
        }
    }
}

/// 相づち（相手の話の間の「うん」「なるほど」）
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum BackchannelMode {
    /// 出力の名前がヘッドホンらしければ鳴らし、そうでなければ記録だけ（スピーカーだと音がマイクに回り込んで文字起こしに混ざる）
    #[default]
    Auto,
    /// 鳴らす
    On,
    /// 鳴らすところをログに残すだけ
    Log,
    Off,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct AudioConfig {
    /// マイクの名前の一部（空なら既定）
    pub mic: Option<String>,
    /// スピーカーの名前の一部（空なら既定）
    pub speaker: Option<String>,
    /// 回り込みの除去（鳴らした AI の声をマイクの音から引く）
    pub aec: AecMode,
    /// 合成した声の大きさを文ごとに揃える（Irodori-TTS は文ごとに大きさが違う）
    pub level_voice: bool,
    /// 音量の上限（鳴らす音の大きいところをその場で抑える。文の途中で大きくなるのも抑える）
    pub limit_voice: bool,
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self { mic: None, speaker: None, aec: AecMode::default(), level_voice: true, limit_voice: true }
    }
}

/// 回り込みの除去
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum AecMode {
    /// 出力の名前がヘッドホンらしければ切り、そうでなければ入れる（ヘッドホンでは回り込まない）
    #[default]
    Auto,
    On,
    Off,
}

/// 声紋で割り込みを確かめるか
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum VoiceprintMode {
    /// 出力の名前がヘッドホンらしくなければ（スピーカーなら）確かめる（ヘッドホンでは回り込まないので 0.3 秒で確定する）
    #[default]
    Auto,
    On,
    Off,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct TalkConfig {
    /// 読み上げ中に話したら止める
    pub barge_in: bool,
    /// 割り込みかもしれない音が入ったら、確かめる間 AI の声を絞る（ダッキング。barge_in のときだけ）。
    /// 既定は切: スピーカーだと AI 自身の声の回り込みでも絞り、声の大きさが揺れた（23 秒に 4 回。dist のログ 2026-12-06）
    pub duck: bool,
    /// 読み上げ中の割り込みを、声紋で本人の声と確かめてから確定する（#120）。auto: 出力がスピーカーのときだけ。
    /// 確定まで 0.3 秒から 0.5〜1.0 秒になるが、AI 自身の声や配信の声では止まらない。[models] speaker_model が要る
    pub voiceprint: VoiceprintMode,
    /// 読み上げ中は、スピーカーの回り込みのぶん、割り込みのしきい値をこれだけ上げる（koewa-suite の DEFAULT_ECHO_MARGIN_DB）
    pub echo_margin_db: f64,
    /// 割り込みに要る声の長さ
    pub barge_min_sec: f64,
    /// 再生を渡し終えてからも、これだけは鳴っているとみなす（Bluetooth は渡してから鳴り終わるまで 0.36 秒ほどかかった）
    pub echo_tail_sec: f64,
    /// 文字起こしの信頼度がこれ未満で、内容が乏しければ捨てる
    pub confidence_min: f64,
    /// 先に合成しておくかたまりの数
    pub tts_lookahead: usize,
    /// 相手が話している間に、途中の文字起こしで返答の依頼を読ませておく（llama-server だけ）
    pub prefill: bool,
    /// 返事を一文（長くても二文）にするルールを足す（koewa-core だけ。会話のテンポのため）
    pub short_replies: bool,
    /// あらすじと基本情報をシステムプロンプトから出し、履歴の前に置く（koewa-core だけ。記憶を書き換えたあとの返答の遅れを縮める）。false で koewa-suite と同じ並び
    pub memory_before_history: bool,
    /// 会話から覚える（記憶の整理。4 往復ごと。llama-server は記憶の枠を足すので VRAM が約 0.5 GB 増える）
    pub remember: bool,
    /// 相手の話の間に相づちを鳴らす
    pub backchannel: BackchannelMode,
    /// 返答の最初の文を書いたら、続きを書かせる前に読み始める（koewa-core だけ。llama-server だけ）
    pub speak_first_sentence: bool,
    /// 自分の気持ちと意見を持たせる（相手に合わせるだけ・言葉をなぞるだけの返事を減らす。koewa-core だけ）
    pub own_views: bool,
    /// 時間の流れの注を添える（前回の会話はいつか・今回の会話はいつからか。koewa-core だけ）
    pub time_sense: bool,
    /// 気分と相手との距離を持たせる（相手の言葉で動き、時間で戻る。koewa-suite の psyche の気分と絆）
    pub mood: bool,
    /// 記憶の整理のあと、同じ往復を LLM に振り返らせて、気持ち・距離・思い出・自分の好き嫌いを整理する（mood と remember が要る）
    pub reflect: bool,
    /// 聞き取りがあいまいな語（Whisper のトークンの確率が低い所）を返答の依頼に添え、話に合わなければ聞き返してもらう（koewa-core だけ）
    pub ask_back: bool,
    /// 相手の声の様子（大きさ・高さ・速さ・間・笑い。いつもからはっきり外れたときだけ）を短い注で伝える（CPU で数 ms。koewa-core だけ）
    pub voice_cues: bool,
    /// 相手の呼び方（「おかん」）と口癖に寄せる注を添える。聞き違いと言い直された語が出たら、そう伝える（#105 Stage 4）
    pub mirror_words: bool,
    /// キャラの話し方をそろえる: 一人称の言い間違いを直し、口調がずれた次の 1 回だけ注意を添え、ずれた返答は実例に取らない（koewa-suite の persona_guard）
    pub persona_guard: bool,
    /// 自分の小さな一日（朝・昼・夕方・夜）を 1 日 1 回、空き時間に LLM で書き、自分のことを聞かれたとき・話をせがまれたときの種にする（koewa-suite の own_day。心に持つので mood が要る）
    pub own_day: bool,
    /// 返答に「間」と息遣い・感情を出す: プロンプトで間と息遣いと感情の印（[[fear]]／[[sad]]）を誘発し、かたまりの間に無音を挟み、印の感情を話速と間に反映する（koewa-core だけ。Issue #104）
    pub pause_emotion: bool,
    /// かたまりの間の無音: 読点「、」のあと（ms）
    pub pause_comma_ms: u32,
    /// かたまりの間の無音: 句点「。」のあと（ms）
    pub pause_sentence_ms: u32,
    /// かたまりの間の無音: 「！」「？」のあと（ms）
    pub pause_exclamation_ms: u32,
    /// かたまりの間の無音: 「…」「ーー」のあと（ms）
    pub pause_ellipsis_ms: u32,
}

impl Default for TalkConfig {
    fn default() -> Self {
        Self { barge_in: true, duck: false, voiceprint: VoiceprintMode::default(), echo_margin_db: 6.0, barge_min_sec: 0.3, echo_tail_sec: 0.5, confidence_min: 0.45, tts_lookahead: 3, prefill: true, short_replies: true, memory_before_history: true, remember: true, backchannel: BackchannelMode::Auto, speak_first_sentence: true, own_views: true, time_sense: true, mood: true, reflect: true, ask_back: true, voice_cues: true, persona_guard: true, mirror_words: true, own_day: true, pause_emotion: true, pause_comma_ms: 160, pause_sentence_ms: 320, pause_exclamation_ms: 380, pause_ellipsis_ms: 650 }
    }
}

impl TalkConfig {
    /// かたまりの間の無音の設定（turn::chunking の PauseConfig へ）
    pub fn pause_config(&self) -> crate::turn::chunking::PauseConfig {
        crate::turn::chunking::PauseConfig { comma_ms: self.pause_comma_ms, sentence_ms: self.pause_sentence_ms, exclamation_ms: self.pause_exclamation_ms, ellipsis_ms: self.pause_ellipsis_ms }
    }
}

/// 会話の履歴と覚えていることの保存
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct StorageConfig {
    /// 保存のフォルダ（相対パスなら設定ファイルの隣から）。DB と取り込みのコピーを置く
    pub dir: PathBuf,
    /// 会話の往復を保存し、次に始めたときに続きから話す
    pub save_history: bool,
}

impl Default for StorageConfig {
    fn default() -> Self {
        Self { dir: PathBuf::from(DEFAULT_STORAGE_DIR), save_history: true }
    }
}

/// 体のリズム（koewa-core だけ。眠気・空腹・話し疲れを注で伝える）
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct BodyConfig {
    pub enabled: bool,
    /// キャラの寝る時刻（時。0.5 なら 0:30）
    pub sleep_hour: f64,
    /// キャラの起きる時刻（時）
    pub wake_hour: f64,
}

impl Default for BodyConfig {
    fn default() -> Self {
        Self { enabled: true, sleep_hour: DEFAULT_SLEEP_HOUR, wake_hour: DEFAULT_WAKE_HOUR }
    }
}

const DEFAULT_SLEEP_HOUR: f64 = 0.5;
const DEFAULT_WAKE_HOUR: f64 = 7.5;

impl BodyConfig {
    pub fn schedule(&self) -> crate::llm::body::Schedule {
        crate::llm::body::Schedule { sleep_hour: self.sleep_hour, wake_hour: self.wake_hour }
    }
}

/// 文字起こし
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields, default)]
pub struct SttConfig {
    /// 文字起こしに渡す語彙（「、」区切り）。書けば人格の名前から作る語彙の代わりに使う。空文字なら語彙なし（覚えた語も足さない）
    pub hotwords: Option<String>,
    /// 会話から覚えた語（訂正で言い直した語・はっきり 2 日聞いた固有名詞）を、起動のときに語彙の後ろへ足す（#105 Stage 4）
    pub learn_hotwords: bool,
}

impl Default for SttConfig {
    fn default() -> Self {
        Self { hotwords: None, learn_hotwords: true }
    }
}

/// 天気（koewa-suite の TALK_WEATHER）。Open-Meteo に緯度・経度だけを送り、今と今日・明日の天気を注に添える
#[derive(Debug, Clone, Deserialize, Default)]
#[serde(deny_unknown_fields, default)]
pub struct WeatherConfig {
    pub enabled: bool,
    /// 緯度（例: 34.69）。市区町村くらいの粗さで足りる
    pub latitude: Option<f64>,
    /// 経度（例: 135.50）
    pub longitude: Option<f64>,
    /// 注に出す地名（例: 大阪）。空なら出さない
    pub place: String,
}

impl WeatherConfig {
    /// 使うなら（緯度, 経度）。enabled で緯度・経度が無い・範囲外ならエラー
    pub fn coords(&self) -> Result<Option<(f64, f64)>> {
        if !self.enabled {
            return Ok(None);
        }
        match (self.latitude, self.longitude) {
            (Some(lat), Some(lon)) if (-90.0..=90.0).contains(&lat) && (-180.0..=180.0).contains(&lon) => Ok(Some((lat, lon))),
            (Some(lat), Some(lon)) => anyhow::bail!("[weather] の緯度・経度が範囲外（{lat}・{lon}）"),
            _ => anyhow::bail!("[weather] enabled = true には latitude と longitude が要る"),
        }
    }
}

/// 保存のフォルダの既定（設定ファイルの隣）
const DEFAULT_STORAGE_DIR: &str = "data";
/// かたまりの間の無音の上限（ms。これより長いと割り込みへの反応が鈍る）
const MAX_PAUSE_MS: u32 = 5_000;

/// 人格（書いた項目だけ既定を上書きする）
#[derive(Debug, Clone, Deserialize, Default)]
#[serde(deny_unknown_fields, default)]
pub struct ProfileConfig {
    pub ai_name: Option<String>,
    pub first_person: Option<String>,
    pub relationship: Option<String>,
    pub personality: Option<String>,
    pub tone: Option<String>,
    pub quirks: Option<String>,
    pub background: Option<String>,
    pub user_name: Option<String>,
    pub user_call: Option<String>,
    pub examples: Option<String>,
}

impl ProfileConfig {
    pub fn to_profile(&self) -> Profile {
        self.apply(Profile::default())
    }

    /// 書いた項目だけ d を上書きする（d は既定か、koewa-suite から取り込んだ人格）
    pub fn apply(&self, d: Profile) -> Profile {
        let pick = |v: &Option<String>, d: String| v.clone().unwrap_or(d);
        Profile {
            ai_name: pick(&self.ai_name, d.ai_name),
            first_person: pick(&self.first_person, d.first_person),
            relationship: pick(&self.relationship, d.relationship),
            personality: pick(&self.personality, d.personality),
            tone: pick(&self.tone, d.tone),
            quirks: pick(&self.quirks, d.quirks),
            background: pick(&self.background, d.background),
            user_name: pick(&self.user_name, d.user_name),
            user_call: pick(&self.user_call, d.user_call),
            examples: pick(&self.examples, d.examples),
        }
    }
}

impl Config {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("設定ファイル {} を読めない（scripts\\setup.ps1 で作れる）", path.display()))?;
        let mut c = Self::parse(&text).with_context(|| format!("設定ファイル {} が読めない", path.display()))?;
        c.base_dir = path.parent().map(Path::to_path_buf).unwrap_or_default();
        // 相対パスは設定ファイルのあるフォルダ基準にする（exe をどこから起動しても同じ場所を読む）
        let base = c.base_dir.clone();
        let resolve = |p: &mut PathBuf| {
            if p.is_relative() {
                *p = base.join(&*p);
            }
        };
        resolve(&mut c.models.whisper_dir);
        resolve(&mut c.models.tts_model);
        resolve(&mut c.models.tts_decoder);
        resolve(&mut c.models.tts_tokenizer_dir);
        resolve(&mut c.models.voice);
        if let Some(p) = &mut c.models.embedding_dir {
            resolve(p);
        }
        if let Some(p) = &mut c.models.speaker_model {
            resolve(p);
        }
        if let Some(p) = &mut c.llm.llama_server_exe {
            resolve(p);
        }
        Ok(c)
    }

    /// 重み・トークナイザ・声のファイルがそろっているか確かめる。
    /// 足りないものを全部まとめて知らせる（1つ直しては次で止まる、を避ける）。
    pub fn check_model_files(&self) -> Result<()> {
        let m = &self.models;
        let mut missing: Vec<String> = Vec::new();
        let mut need_file = |label: &str, p: &Path| {
            if !p.is_file() {
                missing.push(format!("{label}: {}", p.display()));
            }
        };
        need_file("[models] whisper_dir の config.json", &m.whisper_dir.join("config.json"));
        need_file("[models] whisper_dir の model.safetensors", &m.whisper_dir.join("model.safetensors"));
        need_file("[models] whisper_dir の tokenizer.json", &m.whisper_dir.join("tokenizer.json"));
        need_file("[models] tts_model", &m.tts_model);
        need_file("[models] tts_decoder", &m.tts_decoder);
        need_file("[models] tts_tokenizer_dir の tokenizer.json", &m.tts_tokenizer_dir.join("tokenizer.json"));
        need_file("[models] tts_tokenizer_dir の tokenizer_config.json", &m.tts_tokenizer_dir.join("tokenizer_config.json"));
        need_file("[models] voice", &m.voice);
        if self.memory.retrieval == Retrieval::Vector {
            if let Some(dir) = &m.embedding_dir {
                need_file("[models] embedding_dir の config.json", &dir.join("config.json"));
                need_file("[models] embedding_dir の tokenizer.json", &dir.join("tokenizer.json"));
                need_file("[models] embedding_dir の model.safetensors", &dir.join("model.safetensors"));
            }
        }
        if self.talk.voiceprint != VoiceprintMode::Off {
            if let Some(p) = &m.speaker_model {
                need_file("[models] speaker_model", p);
            }
        }
        if missing.is_empty() {
            Ok(())
        } else {
            anyhow::bail!(
                "モデルのファイルが足りない（{} 件）:\n  {}\nscripts\\setup.ps1 を実行するか、koewa.toml のパスを直す",
                missing.len(),
                missing.join("\n  ")
            )
        }
    }

    /// 保存のフォルダ
    pub fn storage_dir(&self) -> PathBuf {
        if self.storage.dir.is_absolute() { self.storage.dir.clone() } else { self.base_dir.join(&self.storage.dir) }
    }

    /// 会話の DB
    pub fn db_path(&self) -> PathBuf {
        self.storage_dir().join(crate::storage::DB_NAME)
    }

    pub fn parse(text: &str) -> Result<Self> {
        let c: Self = toml::from_str(text)?;
        let b = &c.body;
        let in_day = |h: f64| (0.0..crate::llm::body::HOURS_PER_DAY).contains(&h);
        if !in_day(b.sleep_hour) || !in_day(b.wake_hour) || b.sleep_hour == b.wake_hour {
            anyhow::bail!("[body] の sleep_hour・wake_hour は 0 以上 24 未満の違う時刻にする（{}・{}）", b.sleep_hour, b.wake_hour);
        }
        let t = &c.talk;
        if [t.pause_comma_ms, t.pause_sentence_ms, t.pause_exclamation_ms, t.pause_ellipsis_ms].iter().any(|&ms| ms > MAX_PAUSE_MS) {
            anyhow::bail!("[talk] の pause_*_ms は {MAX_PAUSE_MS} 以下にする（{}・{}・{}・{}）", t.pause_comma_ms, t.pause_sentence_ms, t.pause_exclamation_ms, t.pause_ellipsis_ms);
        }
        let m = &c.memory;
        if m.retrieval == Retrieval::Vector && c.models.embedding_dir.is_none() {
            anyhow::bail!("[memory] retrieval = \"vector\" には [models] embedding_dir（ruri-v3-30m のフォルダ）が要る");
        }
        if m.associate && m.retrieval != Retrieval::Vector {
            anyhow::bail!("[memory] associate = true には retrieval = \"vector\" が要る（連想は思い出しのスレッドの中でたどる）");
        }
        if !(0.0..=1.0).contains(&m.recall_min_score) || m.recall_wait_ms > MAX_RECALL_WAIT_MS {
            anyhow::bail!("[memory] の recall_min_score は 0〜1、recall_wait_ms は {MAX_RECALL_WAIT_MS} 以下にする（{}・{}）", m.recall_min_score, m.recall_wait_ms);
        }
        if !(1..=MAX_HISTORY_TURNS).contains(&m.history_turns) || !(1..=m.history_turns).contains(&m.history_step) {
            anyhow::bail!("[memory] の history_turns は 1〜{MAX_HISTORY_TURNS}、history_step は 1〜history_turns にする（{}・{}）", m.history_turns, m.history_step);
        }
        c.weather.coords()?;
        Ok(c)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIN: &str = r#"
[models]
whisper_dir = "w"
tts_model = "m.safetensors"
tts_decoder = "d.safetensors"
tts_tokenizer_dir = "tok"
voice = "v.speaker.safetensors"
"#;

    #[test]
    fn weather_needs_coordinates_in_range_when_enabled() {
        assert!(Config::parse(MIN).is_ok_and(|c| c.weather.coords().is_ok_and(|w| w.is_none())));
        let ok = Config::parse(&format!("{MIN}\n[weather]\nenabled = true\nlatitude = 34.69\nlongitude = 135.5\nplace = \"大阪\"\n")).unwrap();
        assert_eq!(ok.weather.coords().unwrap(), Some((34.69, 135.5)));
        assert!(Config::parse(&format!("{MIN}\n[weather]\nenabled = true\nlatitude = 34.69\n")).is_err());
        assert!(Config::parse(&format!("{MIN}\n[weather]\nenabled = true\nlatitude = 95.0\nlongitude = 135.5\n")).is_err());
        assert!(Config::parse(&format!("{MIN}\n[weather]\nlatitude = 95.0\n")).is_ok(), "使わないなら見ない");
    }

    #[test]
    fn body_hours_must_be_distinct_hours_of_the_day() {
        assert!(Config::parse(MIN).is_ok_and(|c| c.body.enabled && c.body.sleep_hour == 0.5));
        assert!(Config::parse(&format!("{MIN}\n[body]\nsleep_hour = 23.0\nwake_hour = 6.5\n")).is_ok());
        assert!(Config::parse(&format!("{MIN}\n[body]\nsleep_hour = 24.5\n")).is_err());
        assert!(Config::parse(&format!("{MIN}\n[body]\nsleep_hour = 7.5\n")).is_err());
    }

    #[test]
    fn defaults_fill_missing_sections() -> Result<()> {
        let c = Config::parse(MIN)?;
        assert_eq!(c.llm.backend, LlmBackend::Llama);
        assert_eq!(c.llm.model, "gemma4:26b-a4b-it-qat");
        assert!(c.talk.barge_in && c.talk.echo_margin_db == 6.0);
        assert_eq!(c.profile.to_profile(), Profile::default());
        Ok(())
    }

    #[test]
    fn overrides_and_rejects_typos() -> Result<()> {
        let c = Config::parse(&format!("{MIN}\n[profile]\nai_name = \"あおい\"\n[llm]\nbackend = \"ollama\"\nmodel = \"elyza-jp:8b\"\n"))?;
        assert_eq!(c.profile.to_profile().ai_name, "あおい");
        assert_eq!(c.llm.backend, LlmBackend::Ollama);
        assert_eq!(Config::parse(MIN)?.talk.backchannel, BackchannelMode::Auto);
        assert_eq!(Config::parse(MIN)?.audio.aec, AecMode::Auto);
        assert_eq!(Config::parse(&format!("{MIN}\n[audio]\naec = \"off\"\n"))?.audio.aec, AecMode::Off);
        assert_eq!(Config::parse(&format!("{MIN}
[talk]
backchannel = \"on\"
"))?.talk.backchannel, BackchannelMode::On);
        assert!(Config::parse(&format!("{MIN}
[talk]
backchannel = \"yes\"
")).is_err());
        assert!(Config::parse(&format!("{MIN}\n[talk]\nbarge = true\n")).is_err(), "知らない項目はエラー");
        Ok(())
    }

    #[test]
    fn pause_emotion_defaults_and_overrides() -> Result<()> {
        let c = Config::parse(MIN)?;
        assert!(c.talk.pause_emotion);
        assert_eq!(c.talk.pause_config(), crate::turn::chunking::PauseConfig::default());
        let c = Config::parse(&format!("{MIN}\n[talk]\npause_emotion = false\npause_sentence_ms = 300\n"))?;
        assert!(!c.talk.pause_emotion && c.talk.pause_config().sentence_ms == 300);
        assert!(Config::parse(&format!("{MIN}\n[talk]\npause_sentence_ms = 6000\n")).is_err(), "長すぎる間はエラー");
        Ok(())
    }

    #[test]
    fn memory_retrieval_defaults_to_bigram_and_vector_needs_a_model() -> Result<()> {
        let c = Config::parse(MIN)?;
        assert_eq!(c.memory.retrieval, Retrieval::Bigram);
        assert!(c.models.embedding_dir.is_none());
        assert!(Config::parse(&format!("{MIN}\n[memory]\nretrieval = \"vector\"\n")).is_err(), "モデルが無いとエラー");
        let with_model = MIN.replace("[models]\n", "[models]\nembedding_dir = \"ruri\"\n");
        let c = Config::parse(&format!("{with_model}\n[memory]\nretrieval = \"vector\"\nrecall_exchanges = 1\n"))?;
        assert_eq!((c.memory.retrieval, c.memory.recall_exchanges), (Retrieval::Vector, 1));
        assert!(Config::parse(&format!("{with_model}\n[memory]\nrecall_min_score = 1.5\n")).is_err());
        assert!(Config::parse(&format!("{with_model}\n[memory]\nrecall_wait_ms = 5000\n")).is_err());
        assert!(!c.memory.associate, "連想は既定で切る");
        assert!(Config::parse(&format!("{with_model}\n[memory]\nassociate = true\n")).is_err(), "連想は vector が要る");
        assert!(Config::parse(&format!("{with_model}\n[memory]\nretrieval = \"vector\"\nassociate = true\n"))?.memory.associate);
        Ok(())
    }

    #[test]
    fn history_window_is_configurable_and_checked() -> Result<()> {
        let c = Config::parse(MIN)?;
        assert_eq!((c.memory.history_turns, c.memory.history_step), (12, 4), "既定は従来どおり");
        let c = Config::parse(&format!("{MIN}\n[memory]\nhistory_turns = 8\nhistory_step = 2\n"))?;
        assert_eq!((c.memory.history_turns, c.memory.history_step), (8, 2));
        assert!(Config::parse(&format!("{MIN}\n[memory]\nhistory_turns = 0\n")).is_err());
        assert!(Config::parse(&format!("{MIN}\n[memory]\nhistory_turns = 65\n")).is_err());
        assert!(Config::parse(&format!("{MIN}\n[memory]\nhistory_step = 0\n")).is_err());
        assert!(Config::parse(&format!("{MIN}\n[memory]\nhistory_turns = 3\n")).is_err(), "既定の step 4 は窓より長い");
        Ok(())
    }

    #[test]
    fn relative_model_paths_resolve_next_to_the_config() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("koewa.toml");
        std::fs::write(&path, MIN)?;
        let c = Config::load(&path)?;
        assert_eq!(c.models.tts_model, dir.path().join("m.safetensors"));
        assert_eq!(c.models.voice, dir.path().join("v.speaker.safetensors"));
        // 足りないファイルはまとめて知らせる
        let err = c.check_model_files().unwrap_err().to_string();
        assert!(err.contains("tts_model") && err.contains("voice") && err.contains("setup.ps1"), "{err}");
        // そろえば通る
        for rel in [
            "w/config.json",
            "w/model.safetensors",
            "w/tokenizer.json",
            "m.safetensors",
            "d.safetensors",
            "tok/tokenizer.json",
            "tok/tokenizer_config.json",
            "v.speaker.safetensors",
        ] {
            let p = dir.path().join(rel);
            std::fs::create_dir_all(p.parent().unwrap())?;
            std::fs::write(p, b"x")?;
        }
        c.check_model_files()?;
        Ok(())
    }

    #[test]
    fn storage_dir_is_next_to_the_config() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("koewa.toml");
        std::fs::write(&path, MIN)?;
        let c = Config::load(&path)?;
        assert_eq!(c.db_path(), dir.path().join("data").join(crate::storage::DB_NAME));
        assert!(c.storage.save_history);
        let base = Profile { ai_name: "あめめ".into(), tone: "敬語".into(), ..Profile::default() };
        let c = Config::parse(&format!("{MIN}\n[profile]\ntone = \"タメ口\"\n"))?;
        let p = c.profile.apply(base);
        assert_eq!((p.ai_name.as_str(), p.tone.as_str()), ("あめめ", "タメ口"), "書いた項目だけ上書き");
        Ok(())
    }
}
