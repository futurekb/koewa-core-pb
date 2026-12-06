//! 会話の履歴と覚えていることの保存（SQLite。既定は設定ファイルの隣の data/koewa.sqlite3）。
//! - exchanges: 1 往復ずつ（声ごと）。遮られた返答は聞こえたところまでにして interrupted を立てる（「……」の印は付けない）
//! - facts: 覚えていること。fact（声ごとに会話から覚えたこと）・user（どの声も知っている相手の基本情報）・explicit（「覚えといて」と頼まれたこと）
//! - companions: 声ごとの人格とあらすじ / kv: 相手の名前など、声によらないもの / imports: koewa-suite から取り込んだ記録
//!
//! 版は PRAGMA user_version で持つ。古い版を開いたら、移す前に `<DB>.bak-YYYYMMDD-<理由>` を残す（VACUUM INTO で、WAL の分も入る）。
//! 会話から覚えること（記憶の整理、llm::memory）は facts・companions を書き換える。その日に初めて書き換える前に `.bak-YYYYMMDD-memory` を残す。
//! 版 2: exchanges.memorized（整理した往復）。版 1 から移すときは、それまでの往復を整理済みにする（全部を整理し直さないため）。
//! 版 3: psyche（声ごとの心の状態。llm::psyche の JSON）。
//! 版 4: embeddings（facts・往復のベクトル。recall。正本ではなく、いつでも作り直せる派生データ。#105）。
//! 版 5: concepts ほか（概念と関係のネットワーク。連想。concepts.rs。#105 Stage 2）。
//! 版 6: facts の強さと保管・あらすじの章（strength.rs。#105 Stage 3）。facts は消さず、記憶の整理は差分で書く。
//! 版 7: heard_unsure・misheard（文字起こしがあいまいだった語と、訂正された聞き違い。hearing.rs。聞き違いを記憶で強めない）。

pub mod concepts;
pub mod hearing;
pub mod import;
pub mod strength;
pub mod vocabulary;

use crate::llm::chat::{Message, Role};
use crate::llm::memory::{MemoryState, Turn, USER_FACTS_MAX};
use crate::llm::prompt::{Memory, Profile};
use crate::recall::index::{ItemKey, ItemKind};
use anyhow::{Context, Result, bail};
use rusqlite::{Connection, OptionalExtension, Transaction, params};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// DB のファイル名（保存のフォルダの中）
pub const DB_NAME: &str = "koewa.sqlite3";
/// どの声からも見える記憶の声
pub const SHARED_VOICE: &str = "";
/// 声の名前が空・使えない文字だけのときの声（koewa-suite の DEFAULT_VOICE_KEY）
pub const DEFAULT_VOICE_KEY: &str = "default";
/// 声のファイルの末尾（voices/<声>.speaker.safetensors）
const SPEAKER_SUFFIX: &str = ".speaker.safetensors";
/// 今の DB の版
const SCHEMA_VERSION: i64 = 8;
/// 記憶を書き換える前の、1 日 1 回のバックアップの理由
const MEMORY_BACKUP_REASON: &str = "memory";
/// 別のスレッドや画面が書いている間に待つ長さ
const BUSY_TIMEOUT: Duration = Duration::from_secs(2);
/// kv の鍵: どの声も知っている相手の名前（koewa-suite の user_profile.json の user_name）
pub(crate) const KV_USER_NAME: &str = "user_name";

/// 履歴の出どころ
pub const SOURCE_TALK: &str = "talk";

const SCHEMA_V1: &str = "
CREATE TABLE exchanges (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    voice TEXT NOT NULL,
    user_text TEXT NOT NULL,
    reply TEXT NOT NULL,
    created_at REAL NOT NULL,
    interrupted INTEGER NOT NULL DEFAULT 0,
    source TEXT NOT NULL DEFAULT 'talk',
    UNIQUE (voice, created_at, user_text)
);
CREATE INDEX exchanges_by_voice ON exchanges (voice, created_at);
CREATE TABLE facts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    voice TEXT NOT NULL,
    kind TEXT NOT NULL,
    text TEXT NOT NULL,
    created_at REAL NOT NULL,
    source TEXT NOT NULL DEFAULT '',
    UNIQUE (voice, kind, text)
);
CREATE TABLE companions (
    voice TEXT PRIMARY KEY,
    profile TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '',
    updated_at REAL NOT NULL
);
CREATE TABLE kv (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE imports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    at REAL NOT NULL,
    source TEXT NOT NULL,
    copy_dir TEXT NOT NULL,
    summary TEXT NOT NULL
);
";

/// 版 1 → 2: 記憶の整理をした往復の印。それまでの往復は整理済みとみなす
const SCHEMA_V2: &str = "
ALTER TABLE exchanges ADD COLUMN memorized INTEGER NOT NULL DEFAULT 0;
UPDATE exchanges SET memorized = 1;
";

/// 版 2 → 3: 声ごとの心の状態（気質・気分・相手との距離。JSON）
const SCHEMA_V3: &str = "
CREATE TABLE psyche (
    voice TEXT PRIMARY KEY,
    state TEXT NOT NULL,
    updated_at REAL NOT NULL
);
";

/// 版 3 → 4: facts・往復のベクトル（recall の派生データ）。
/// vec は f32 のリトルエンディアンを並べたもの（sqlite-vec の vec0 にそのまま移せる形）。dim = 0・空の vec は「入れない」と決めた印（秘密らしいもの）
const SCHEMA_V4: &str = "
CREATE TABLE embeddings (
    kind TEXT NOT NULL,
    ref_id INTEGER NOT NULL,
    model TEXT NOT NULL,
    dim INTEGER NOT NULL,
    vec BLOB NOT NULL,
    created_at REAL NOT NULL,
    PRIMARY KEY (kind, ref_id, model)
);
";

/// ベクトルにする記憶の 1 件（まだベクトルが無いもの）
#[derive(Debug, Clone, PartialEq)]
pub struct PendingItem {
    pub kind: ItemKind,
    pub id: i64,
    pub text: String,
}

/// 思い出した往復
#[derive(Debug, Clone, PartialEq)]
pub struct ExchangeRow {
    pub id: i64,
    pub created_at: f64,
    pub user_text: String,
    pub reply: String,
}

/// 覚えていることの種類
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FactKind {
    /// 声ごとに、会話から覚えたこと
    Fact,
    /// どの声も知っている相手の基本情報（声は SHARED_VOICE）
    User,
    /// 「覚えといて」と頼まれたこと（声ごと、または SHARED_VOICE）
    Explicit,
}

impl FactKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::Fact => "fact",
            Self::User => "user",
            Self::Explicit => "explicit",
        }
    }
}

/// 声のファイルから、声の名前（koewa-suite の voice_key と同じ形）
pub fn voice_key(voice_file: &Path) -> String {
    let name = voice_file.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let stem = name.strip_suffix(SPEAKER_SUFFIX).map(str::to_string).unwrap_or_else(|| {
        voice_file.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()
    });
    sanitize_voice(&stem)
}

/// 使えない文字（\ / : * ? " < > | と空白）を _ にする（koewa-suite の _UNSAFE_RE）
pub fn sanitize_voice(name: &str) -> String {
    let mut out = String::new();
    let mut in_bad = false;
    for ch in name.chars() {
        let bad = matches!(ch, '\\' | '/' | ':' | '*' | '?' | '"' | '<' | '>' | '|') || ch.is_whitespace();
        if bad {
            if !in_bad {
                out.push('_');
            }
        } else {
            out.push(ch);
        }
        in_bad = bad;
    }
    let trimmed = out.trim_matches(|c| c == '.' || c == '_');
    if trimmed.is_empty() { DEFAULT_VOICE_KEY.to_string() } else { trimmed.to_string() }
}

/// 今の時刻（1970 年からの秒。koewa-suite の time.time() と同じ）
pub fn now_secs() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or_default()
}

/// 覚えていることの 1 件（取り込みで書くとき）
#[derive(Debug, Clone, PartialEq)]
pub struct FactRow {
    pub voice: String,
    pub text: String,
    pub created_at: f64,
}

/// 記憶の整理で書く、記憶の強さとあらすじの章（Stage 3）
#[derive(Debug, Clone, Default)]
pub struct Learned {
    /// 新しく覚えたことの文 → 気持ちの強さ（0〜1）
    pub intensity: std::collections::HashMap<String, f64>,
    /// もう覚えていて、相手がまた話したこと（強める）
    pub reinforced: Vec<String>,
    /// あらすじに書き足した文と、その章（「2026-12」）
    pub summary_added: String,
    pub period: String,
    pub now: f64,
}

pub struct Store {
    conn: Connection,
    path: PathBuf,
}

impl Store {
    /// 開く（無ければ作る）。古い版なら、移す前にバックアップを残す
    pub fn open(path: &Path) -> Result<Self> {
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir).with_context(|| format!("{} を作れない", dir.display()))?;
        }
        let conn = Connection::open(path).with_context(|| format!("{} を開けない", path.display()))?;
        conn.busy_timeout(BUSY_TIMEOUT)?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        let store = Self { conn, path: path.to_path_buf() };
        store.migrate()?;
        Ok(store)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    fn version(&self) -> Result<i64> {
        Ok(self.conn.pragma_query_value(None, "user_version", |r| r.get(0))?)
    }

    fn migrate(&self) -> Result<()> {
        let v = self.version()?;
        if v > SCHEMA_VERSION {
            bail!("{} は新しい版の koewa で作られている（版 {v}。この koewa は {SCHEMA_VERSION} まで）", self.path.display());
        }
        if v == SCHEMA_VERSION {
            return Ok(());
        }
        if v == 0 {
            let tables: i64 = self.conn.query_row("SELECT COUNT(*) FROM sqlite_master WHERE type = 'table'", [], |r| r.get(0))?;
            if tables > 0 {
                bail!("{} は koewa の DB ではない（表があるのに版が無い）", self.path.display());
            }
        } else {
            let bak = self.backup(&format!("schema-v{v}"))?;
            tracing::info!("DB を版 {v} から {SCHEMA_VERSION} に移す前にバックアップした: {}", bak.display());
        }
        let steps: String = [(1, SCHEMA_V1), (2, SCHEMA_V2), (3, SCHEMA_V3), (4, SCHEMA_V4), (5, concepts::SCHEMA_V5), (6, strength::SCHEMA_V6), (7, hearing::SCHEMA_V7), (8, vocabulary::SCHEMA_V8)].iter().filter(|(to, _)| *to > v).map(|(_, sql)| *sql).collect();
        self.conn.execute_batch(&format!("BEGIN; {steps} PRAGMA user_version = {SCHEMA_VERSION}; COMMIT;"))?;
        Ok(())
    }

    /// 今の中身を `<DB>.bak-YYYYMMDD-<理由>` に写す（同じ名前があれば -2, -3 …を付ける）。写した先を返す
    pub fn backup(&self, reason: &str) -> Result<PathBuf> {
        let day = chrono::Local::now().format("%Y%m%d");
        let base = format!("{}.bak-{day}-{reason}", self.path.display());
        let mut dest = PathBuf::from(&base);
        let mut n = 2;
        while dest.exists() {
            dest = PathBuf::from(format!("{base}-{n}"));
            n += 1;
        }
        let s = dest.to_str().with_context(|| format!("バックアップの名前が文字にならない: {}", dest.display()))?;
        self.conn.execute("VACUUM INTO ?1", [s]).with_context(|| format!("{} にバックアップできない", dest.display()))?;
        Ok(dest)
    }

    /// その日にまだ無ければ `<DB>.bak-YYYYMMDD-<理由>` を残す（記憶を書き換える前。koewa-suite と同じく 1 日 1 回）
    pub fn backup_daily(&self, reason: &str) -> Result<Option<PathBuf>> {
        let day = chrono::Local::now().format("%Y%m%d");
        let dest = PathBuf::from(format!("{}.bak-{day}-{reason}", self.path.display()));
        if dest.exists() {
            return Ok(None);
        }
        Ok(Some(self.backup(reason)?))
    }

    /// 何か入っているか（取り込みの前のバックアップを要るか決める）
    pub fn is_empty(&self) -> Result<bool> {
        let n: i64 = self.conn.query_row(
            "SELECT (SELECT COUNT(*) FROM exchanges) + (SELECT COUNT(*) FROM facts) + (SELECT COUNT(*) FROM companions) + (SELECT COUNT(*) FROM kv)",
            [],
            |r| r.get(0),
        )?;
        Ok(n == 0)
    }

    // ── 履歴 ──

    /// 1 往復を足して id を返す。同じ声・時刻・発言がもうあればエラー（別の行の id を返すと、取り消しで別の往復を消してしまう）
    pub fn add_exchange(&self, voice: &str, user: &str, reply: &str, at: f64) -> Result<i64> {
        if add_exchange_in(&self.conn, voice, user, reply, at, false, SOURCE_TALK, false)? == 0 {
            bail!("同じ時刻・発言の往復がもうある（声 {voice}）");
        }
        Ok(self.conn.last_insert_rowid())
    }

    /// 返答を書き換える（遮られたら聞こえたところまで。回り込みだったら全文に戻す）
    pub fn update_reply(&self, id: i64, reply: &str, interrupted: bool) -> Result<()> {
        self.conn.execute("UPDATE exchanges SET reply = ?1, interrupted = ?2 WHERE id = ?3", params![reply, interrupted, id])?;
        // 文が変わったのでベクトルも作り直す（recall が次の見回りで拾う）
        self.conn.execute("DELETE FROM embeddings WHERE kind = 'exchange' AND ref_id = ?1", [id])?;
        Ok(())
    }

    // ── ベクトル（recall の派生データ） ──

    /// まだ model のベクトルが無い記憶（新しい順に limit 件まで）。facts（声のもの・頼まれたもの）と、声の往復。
    /// facts を先に返す（数が少なく、返答の依頼に毎回効くので。往復はその後）
    pub fn pending_embeddings(&self, model: &str, voice: &str, limit: usize) -> Result<Vec<PendingItem>> {
        let mut out = Vec::new();
        let mut st = self.conn.prepare(
            "SELECT f.id, f.text FROM facts f
             WHERE ((f.kind = 'fact' AND f.voice = ?1) OR (f.kind = 'explicit' AND f.voice IN (?1, ?2))) AND f.archived_at IS NULL
               AND NOT EXISTS (SELECT 1 FROM embeddings e WHERE e.kind = 'fact' AND e.ref_id = f.id AND e.model = ?3)
             ORDER BY f.id DESC LIMIT ?4",
        )?;
        let rows = st.query_map(params![voice, SHARED_VOICE, model, limit as i64], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?)))?;
        for row in rows {
            let (id, text) = row?;
            out.push(PendingItem { kind: ItemKind::Fact, id, text });
        }
        let mut st = self.conn.prepare(
            "SELECT s.id, s.text FROM summary_entries s
             WHERE s.voice = ?1 AND NOT EXISTS (SELECT 1 FROM embeddings e WHERE e.kind = 'summary' AND e.ref_id = s.id AND e.model = ?2)
             ORDER BY s.id DESC LIMIT ?3",
        )?;
        let room = limit.saturating_sub(out.len());
        let rows = st.query_map(params![voice, model, room as i64], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?)))?;
        for row in rows {
            let (id, text) = row?;
            out.push(PendingItem { kind: ItemKind::Summary, id, text });
        }
        let room = limit.saturating_sub(out.len());
        let mut st = self.conn.prepare(
            "SELECT x.id, x.user_text, x.reply FROM exchanges x
             WHERE x.voice = ?1
               AND NOT EXISTS (SELECT 1 FROM embeddings e WHERE e.kind = 'exchange' AND e.ref_id = x.id AND e.model = ?2)
             ORDER BY x.id DESC LIMIT ?3",
        )?;
        let rows = st.query_map(params![voice, model, room as i64], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?)))?;
        for row in rows {
            let (id, user, reply) = row?;
            out.push(PendingItem { kind: ItemKind::Exchange, id, text: format!("{user}\n{reply}") });
        }
        Ok(out)
    }

    /// ベクトルを書く。None は「入れない」と決めた印（秘密らしいもの。次の見回りで拾い直さない）
    pub fn put_embedding(&self, key: ItemKey, model: &str, vector: Option<&[f32]>) -> Result<()> {
        let (dim, blob) = match vector {
            Some(v) => (v.len(), crate::recall::embed::to_blob(v)),
            None => (0, Vec::new()),
        };
        self.conn.execute(
            "INSERT INTO embeddings (kind, ref_id, model, dim, vec, created_at) VALUES (?1, ?2, ?3, ?4, ?5, ?6)
             ON CONFLICT (kind, ref_id, model) DO UPDATE SET dim = excluded.dim, vec = excluded.vec, created_at = excluded.created_at",
            params![key.0.as_str(), key.1, model, dim as i64, blob, now_secs()],
        )?;
        Ok(())
    }

    /// 声の記憶の model のベクトル（「入れない」印は除く）。記憶の本体が消えたものは含まない
    pub fn embeddings(&self, model: &str, voice: &str) -> Result<Vec<(ItemKey, Vec<f32>)>> {
        let mut st = self.conn.prepare(
            "SELECT e.kind, e.ref_id, e.vec FROM embeddings e
             WHERE e.model = ?1 AND e.dim > 0 AND (
               (e.kind = 'fact' AND e.ref_id IN (SELECT id FROM facts WHERE ((kind = 'fact' AND voice = ?2) OR (kind = 'explicit' AND voice IN (?2, ?3))) AND archived_at IS NULL))
               OR (e.kind = 'exchange' AND e.ref_id IN (SELECT id FROM exchanges WHERE voice = ?2))
               OR (e.kind = 'summary' AND e.ref_id IN (SELECT id FROM summary_entries WHERE voice = ?2)))",
        )?;
        let rows = st.query_map(params![model, voice, SHARED_VOICE], |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?, r.get::<_, Vec<u8>>(2)?)))?;
        let mut out = Vec::new();
        for row in rows {
            let (kind, id, blob) = row?;
            match (ItemKind::parse(&kind), crate::recall::embed::from_blob(&blob)) {
                (Some(k), Some(v)) => out.push(((k, id), v)),
                _ => tracing::warn!("読めないベクトルを飛ばした（{kind} {id}）"),
            }
        }
        Ok(out)
    }

    /// 本体が消えた記憶のベクトルと、今のモデル（model）以外のベクトルを消す。消した数を返す
    pub fn drop_stale_embeddings(&self, model: &str) -> Result<usize> {
        Ok(self.conn.execute(
            "DELETE FROM embeddings WHERE model <> ?1
               OR (kind = 'fact' AND ref_id NOT IN (SELECT id FROM facts WHERE archived_at IS NULL))
               OR (kind = 'summary' AND ref_id NOT IN (SELECT id FROM summary_entries))
               OR (kind = 'exchange' AND ref_id NOT IN (SELECT id FROM exchanges))",
            [model],
        )?)
    }

    /// 記憶の今の文（pending_embeddings と同じ形。往復は発言と返答を改行でつないだもの）。無ければ None
    pub fn item_text(&self, key: ItemKey) -> Result<Option<String>> {
        Ok(match key.0 {
            ItemKind::Fact => self.conn.query_row("SELECT text FROM facts WHERE id = ?1 AND archived_at IS NULL", [key.1], |r| r.get(0)).optional()?,
            ItemKind::Summary => self.conn.query_row("SELECT text FROM summary_entries WHERE id = ?1", [key.1], |r| r.get(0)).optional()?,
            ItemKind::Exchange => self
                .conn
                .query_row("SELECT user_text, reply FROM exchanges WHERE id = ?1", [key.1], |r| Ok(format!("{}\n{}", r.get::<_, String>(0)?, r.get::<_, String>(1)?)))
                .optional()?,
        })
    }

    /// facts の文（id → 文）
    pub fn fact_texts(&self, ids: &[i64]) -> Result<Vec<(i64, String)>> {
        let mut st = self.conn.prepare("SELECT text FROM facts WHERE id = ?1 AND archived_at IS NULL")?;
        let mut out = Vec::new();
        for &id in ids {
            if let Some(t) = st.query_row([id], |r| r.get::<_, String>(0)).optional()? {
                out.push((id, t));
            }
        }
        Ok(out)
    }

    /// 往復（ids の順）
    pub fn exchanges_by_ids(&self, ids: &[i64]) -> Result<Vec<ExchangeRow>> {
        let mut st = self.conn.prepare("SELECT id, created_at, user_text, reply FROM exchanges WHERE id = ?1")?;
        let mut out = Vec::new();
        for &id in ids {
            if let Some(row) = st
                .query_row([id], |r| Ok(ExchangeRow { id: r.get(0)?, created_at: r.get(1)?, user_text: r.get(2)?, reply: r.get(3)? }))
                .optional()?
            {
                out.push(row);
            }
        }
        Ok(out)
    }

    /// 声の新しい往復の id（新しい順に n 件。いまの履歴の窓に入っている分を思い出しから除くため）
    pub fn recent_exchange_ids(&self, voice: &str, n: usize) -> Result<Vec<i64>> {
        // recent_history と同じ往復だけ数える（空の行が混ざると、窓の一番古い往復が思い出しにも出る）
        let mut st = self.conn.prepare("SELECT id FROM exchanges WHERE voice = ?1 AND user_text != '' AND reply != '' ORDER BY created_at DESC, id DESC LIMIT ?2")?;
        let ids = st.query_map(params![voice, n as i64], |r| r.get(0))?.collect::<rusqlite::Result<_>>()?;
        Ok(ids)
    }

    /// 往復を消す（何も聞こえないうちに取り消された）
    pub fn delete_exchange(&self, id: i64) -> Result<()> {
        self.conn.execute("DELETE FROM exchanges WHERE id = ?1", [id])?;
        self.conn.execute("DELETE FROM heard_unsure WHERE exchange_id = ?1", [id])?;
        Ok(())
    }

    // ── 心の状態 ──

    /// その声の心の状態（JSON）。まだ無ければ None
    pub fn psyche(&self, voice: &str) -> Result<Option<String>> {
        Ok(self.conn.query_row("SELECT state FROM psyche WHERE voice = ?1", [voice], |r| r.get(0)).optional()?)
    }

    /// その声の心の状態を書く（毎ターン。小さいので丸ごと）
    pub fn save_psyche(&self, voice: &str, state: &str, at: f64) -> Result<()> {
        self.conn.execute(
            "INSERT INTO psyche (voice, state, updated_at) VALUES (?1, ?2, ?3)
             ON CONFLICT (voice) DO UPDATE SET state = excluded.state, updated_at = excluded.updated_at",
            params![voice, state, at],
        )?;
        Ok(())
    }

    /// その声の、新しいほうから limit 往復の日時（UNIX 秒、古い順）。時間の流れの注と、前回の会話との境目の印に使う
    pub fn recent_exchange_times(&self, voice: &str, limit: usize) -> Result<Vec<f64>> {
        // recent_history と同じ往復だけ（履歴と 1 対 1 にする。境目の印の位置をこれで数える）
        let mut stmt = self.conn.prepare(
            "SELECT created_at FROM exchanges WHERE voice = ?1 AND user_text != '' AND reply != '' ORDER BY created_at DESC, id DESC LIMIT ?2",
        )?;
        let mut times: Vec<f64> = stmt.query_map(params![voice, limit as i64], |r| r.get(0))?.collect::<rusqlite::Result<_>>()?;
        times.reverse();
        Ok(times)
    }

    /// その声の、新しいほうから turns 往復を古い順のメッセージで
    pub fn recent_history(&self, voice: &str, turns: usize) -> Result<Vec<Message>> {
        let mut stmt = self.conn.prepare(
            "SELECT user_text, reply FROM exchanges WHERE voice = ?1 AND user_text != '' AND reply != ''
             ORDER BY created_at DESC, id DESC LIMIT ?2",
        )?;
        let rows: Vec<(String, String)> =
            stmt.query_map(params![voice, turns as i64], |r| Ok((r.get(0)?, r.get(1)?)))?.collect::<rusqlite::Result<_>>()?;
        Ok(rows.into_iter().rev().flat_map(|(u, a)| [Message::new(Role::User, u), Message::new(Role::Assistant, a)]).collect())
    }

    /// まだ整理していない往復（古い順に limit まで）
    pub fn pending_turns(&self, voice: &str, limit: usize) -> Result<Vec<(i64, Turn)>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, user_text, reply, created_at FROM exchanges WHERE voice = ?1 AND memorized = 0
             ORDER BY created_at, id LIMIT ?2",
        )?;
        let rows = stmt.query_map(params![voice, limit as i64], |r| Ok((r.get(0)?, Turn { user: r.get(1)?, reply: r.get(2)?, at: r.get(3)? })))?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }

    pub fn count_pending(&self, voice: &str) -> Result<usize> {
        let n: i64 = self.conn.query_row("SELECT COUNT(*) FROM exchanges WHERE voice = ?1 AND memorized = 0", [voice], |r| r.get(0))?;
        Ok(n as usize)
    }

    pub fn count_exchanges(&self, voice: &str) -> Result<usize> {
        let n: i64 = self.conn.query_row("SELECT COUNT(*) FROM exchanges WHERE voice = ?1", [voice], |r| r.get(0))?;
        Ok(n as usize)
    }

    // ── 人格・覚えていること ──

    /// 取り込んだ人格（無ければ None。あらすじだけの行も None）。相手の名前は、声によらない名前があればそれ（koewa-suite と同じ）
    pub fn profile(&self, voice: &str) -> Result<Option<Profile>> {
        let json: Option<String> =
            self.conn.query_row("SELECT profile FROM companions WHERE voice = ?1", [voice], |r| r.get(0)).optional()?;
        let Some(json) = json.filter(|j| !j.is_empty()) else { return Ok(None) };
        let mut p: Profile = serde_json::from_str(&json).with_context(|| format!("声 {voice} の人格を読めない"))?;
        if let Some(name) = self.kv(KV_USER_NAME)?.filter(|n| !n.is_empty()) {
            p.user_name = name;
        }
        Ok(Some(p))
    }

    /// その声の覚えていること・あらすじと、相手の基本情報（依頼に入れる候補）。
    /// 会話から覚えたことは、はっきり覚えているものだけ（薄れたものは、思い出しで手がかりが強いときだけ出る。Stage 3）。
    /// 基本情報は新しい方から USER_FACTS_MAX まで
    pub fn memory(&self, voice: &str) -> Result<Memory> {
        self.memory_at(voice, now_secs())
    }

    pub(crate) fn memory_at(&self, voice: &str, now: f64) -> Result<Memory> {
        let (mut facts, faded) = self.vivid_facts(voice, now)?;
        // 頼まれた記憶も、関係するものを選んで添える（koewa-suite では別の注にしているが、v1 は facts にまとめる）
        facts.extend(self.facts(&[voice, SHARED_VOICE], FactKind::Explicit)?);
        let user_facts = self.facts(&[SHARED_VOICE], FactKind::User)?;
        let user_facts = user_facts[user_facts.len().saturating_sub(USER_FACTS_MAX)..].to_vec();
        Ok(Memory { facts, summary: self.live_summary(voice)?, user_facts, faded })
    }

    /// 覚えていることを古い順で（voices のどれかの声のもの）
    fn facts(&self, voices: &[&str], kind: FactKind) -> Result<Vec<String>> {
        let mut stmt = self.conn.prepare("SELECT voice, text FROM facts WHERE kind = ?1 AND archived_at IS NULL ORDER BY created_at, id")?;
        let rows: Vec<(String, String)> = stmt.query_map([kind.as_str()], |r| Ok((r.get(0)?, r.get(1)?)))?.collect::<rusqlite::Result<_>>()?;
        Ok(rows.into_iter().filter(|(v, _)| voices.contains(&v.as_str())).map(|(_, t)| t).collect())
    }

    /// 記憶の整理に見せる記憶。名前は今の人格（設定ファイルで上書きした後）から
    pub fn memory_state(&self, voice: &str, profile: &Profile) -> Result<MemoryState> {
        let summary: Option<String> =
            self.conn.query_row("SELECT summary FROM companions WHERE voice = ?1", [voice], |r| r.get(0)).optional()?;
        let user_name = self.kv(KV_USER_NAME)?.filter(|n| !n.is_empty()).unwrap_or_else(|| profile.user_name.clone());
        Ok(MemoryState {
            user_name,
            user_call: profile.user_call.clone(),
            ai_name: profile.ai_name.clone(),
            user_facts: self.facts(&[SHARED_VOICE], FactKind::User)?,
            facts: self.facts(&[voice], FactKind::Fact)?,
            summary: summary.unwrap_or_default(),
        })
    }

    /// 記憶の整理の結果（before → st）を書き、往復 ids を整理済みにする。その日に初めてなら、先にバックアップを残す（残した先を返す）。
    /// facts は差分で書く（無くなったものは消さずに保管する）。learned: 新しく覚えたことの気持ちの強さ・また話して強めること・章に残す文
    /// 名前は、整理で変わったものだけを保存した人格に書く（設定ファイルで上書きした名前は DB に書かない）。
    /// 人格の行が無い声は、名前が変わらなければ既定の人格を書かない（あらすじだけの行にする）
    pub fn save_glean(&mut self, voice: &str, before: &MemoryState, st: &MemoryState, ids: &[i64], learned: &Learned) -> Result<Option<PathBuf>> {
        let backup = self.backup_daily(MEMORY_BACKUP_REASON)?;
        let stored = self.profile(voice)?;
        let names_changed = before.ai_name != st.ai_name || before.user_call != st.user_call || before.user_name != st.user_name;
        let had_profile = stored.is_some();
        let mut profile = stored.unwrap_or_default();
        if before.ai_name != st.ai_name {
            profile.ai_name = st.ai_name.clone();
        }
        if before.user_call != st.user_call {
            profile.user_call = st.user_call.clone();
        }
        if before.user_name != st.user_name {
            profile.user_name = st.user_name.clone();
        }
        let now = learned.now;
        let tx = self.transaction()?;
        if had_profile || names_changed {
            set_companion(&tx, voice, &profile, &st.summary, now_secs())?;
        } else {
            set_summary_only(&tx, voice, &st.summary, now_secs())?;
        }
        let felt = |t: &str| learned.intensity.get(t).copied().unwrap_or(0.0);
        strength::sync_facts(&tx, voice, FactKind::Fact, &st.facts, &felt, MEMORY_BACKUP_REASON, now)?;
        strength::sync_facts(&tx, SHARED_VOICE, FactKind::User, &st.user_facts, &|_| 0.0, MEMORY_BACKUP_REASON, now)?;
        strength::add_summary_entry(&tx, voice, &learned.period, &learned.summary_added, now)?;
        if before.user_name != st.user_name && !st.user_name.is_empty() {
            set_kv(&tx, KV_USER_NAME, &st.user_name)?;
        }
        mark_memorized(&tx, ids)?;
        tx.commit()?;
        if let Err(e) = self.rehearse_facts(voice, &learned.reinforced, now) {
            tracing::warn!("また話したことを強められなかった: {e:#}");
        }
        Ok(backup)
    }

    /// 往復を整理済みにする（記録係の答えが空だったときなど）
    pub fn mark_memorized(&mut self, ids: &[i64]) -> Result<()> {
        let tx = self.transaction()?;
        mark_memorized(&tx, ids)?;
        tx.commit()?;
        Ok(())
    }

    fn kv(&self, key: &str) -> Result<Option<String>> {
        Ok(self.conn.query_row("SELECT value FROM kv WHERE key = ?1", [key], |r| r.get(0)).optional()?)
    }

    /// まとめて書く（取り込み）。途中で失敗したら何も書かない
    pub(crate) fn transaction(&mut self) -> Result<Transaction<'_>> {
        Ok(self.conn.transaction()?)
    }
}

#[allow(clippy::too_many_arguments)]
fn add_exchange_in(conn: &Connection, voice: &str, user: &str, reply: &str, at: f64, interrupted: bool, source: &str, memorized: bool) -> Result<usize> {
    Ok(conn.execute(
        "INSERT OR IGNORE INTO exchanges (voice, user_text, reply, created_at, interrupted, source, memorized) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
        params![voice, user, reply, at, interrupted, source, memorized],
    )?)
}

fn mark_memorized(tx: &Transaction, ids: &[i64]) -> Result<()> {
    for id in ids {
        tx.execute("UPDATE exchanges SET memorized = 1 WHERE id = ?1", [id])?;
    }
    Ok(())
}

/// 声の人格とあらすじを置き換える
pub(crate) fn set_companion(tx: &Transaction, voice: &str, profile: &Profile, summary: &str, at: f64) -> Result<()> {
    tx.execute(
        "INSERT INTO companions (voice, profile, summary, updated_at) VALUES (?1, ?2, ?3, ?4)
         ON CONFLICT (voice) DO UPDATE SET profile = excluded.profile, summary = excluded.summary, updated_at = excluded.updated_at",
        params![voice, serde_json::to_string(profile)?, summary, at],
    )?;
    Ok(())
}

/// その種類の覚えていることを、voices の声の分だけ rows で置き換える（koewa-suite で消したものは消える）
pub(crate) fn replace_facts(tx: &Transaction, voices: &[&str], kind: FactKind, rows: &[FactRow], source: &str) -> Result<usize> {
    for v in voices {
        tx.execute("DELETE FROM facts WHERE voice = ?1 AND kind = ?2", params![v, kind.as_str()])?;
    }
    let mut n = 0;
    for r in rows {
        n += tx.execute(
            "INSERT OR IGNORE INTO facts (voice, kind, text, created_at, source, learned_at) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![r.voice, kind.as_str(), r.text, r.created_at, source, now_secs()],
        )?;
    }
    Ok(n)
}

/// 人格の無い声のあらすじ（profile は空のまま）
fn set_summary_only(tx: &Transaction, voice: &str, summary: &str, at: f64) -> Result<()> {
    tx.execute(
        "INSERT INTO companions (voice, profile, summary, updated_at) VALUES (?1, '', ?2, ?3)
         ON CONFLICT (voice) DO UPDATE SET summary = excluded.summary, updated_at = excluded.updated_at",
        params![voice, summary, at],
    )?;
    Ok(())
}

pub(crate) fn set_kv(tx: &Transaction, key: &str, value: &str) -> Result<()> {
    tx.execute("INSERT INTO kv (key, value) VALUES (?1, ?2) ON CONFLICT (key) DO UPDATE SET value = excluded.value", params![key, value])?;
    Ok(())
}

/// 取り込んだ往復は整理済み（koewa-suite で整理してある）
pub(crate) fn add_imported_exchange(tx: &Transaction, voice: &str, user: &str, reply: &str, at: f64, source: &str) -> Result<usize> {
    add_exchange_in(tx, voice, user, reply, at, false, source, true)
}

pub(crate) fn record_import(tx: &Transaction, source: &Path, copy_dir: &Path, summary: &str, at: f64) -> Result<()> {
    tx.execute(
        "INSERT INTO imports (at, source, copy_dir, summary) VALUES (?1, ?2, ?3, ?4)",
        params![at, source.display().to_string(), copy_dir.display().to_string(), summary],
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store() -> Result<(tempfile::TempDir, Store)> {
        let dir = tempfile::tempdir()?;
        let s = Store::open(&dir.path().join("data").join(DB_NAME))?;
        Ok((dir, s))
    }

    #[test]
    fn psyche_state_is_per_voice_and_overwritten() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let store = Store::open(&dir.path().join("t.db"))?;
        assert_eq!(store.psyche("v")?, None);
        store.save_psyche("v", "{\"a\":1}", 1.0)?;
        store.save_psyche("v", "{\"a\":2}", 2.0)?;
        store.save_psyche("w", "{}", 2.0)?;
        assert_eq!(store.psyche("v")?.as_deref(), Some("{\"a\":2}"));
        Ok(())
    }

    #[test]
    fn exchange_times_are_oldest_first_and_per_voice() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let store = Store::open(&dir.path().join("t.db"))?;
        store.add_exchange("v", "a", "b", 3.0)?;
        store.add_exchange("v", "c", "d", 1.0)?;
        store.add_exchange("w", "e", "f", 2.0)?;
        store.add_exchange("v", "g", "h", 5.0)?;
        assert_eq!(store.recent_exchange_times("v", 2)?, vec![3.0, 5.0]);
        assert_eq!(store.recent_exchange_times("w", 10)?, vec![2.0]);
        Ok(())
    }

    #[test]
    fn voice_key_matches_koewa_suite() {
        assert_eq!(voice_key(Path::new("C:/x/voices/ameme.speaker.safetensors")), "ameme");
        assert_eq!(voice_key(Path::new("v.safetensors")), "v");
        assert_eq!(sanitize_voice("a b::c"), "a_b_c");
        assert_eq!(sanitize_voice("._x_."), "x");
        assert_eq!(sanitize_voice(" "), DEFAULT_VOICE_KEY);
    }

    #[test]
    fn history_round_trip_and_edits() -> Result<()> {
        let (_d, s) = store()?;
        let a = s.add_exchange("v", "おはよう", "おはよー", 1.0)?;
        assert!(s.add_exchange("v", "おはよう", "おはよー", 1.0).is_err(), "同じ往復は 1 つ");
        let b = s.add_exchange("v", "今日は雨", "傘ある？", 2.0)?;
        s.add_exchange("w", "別の声", "うん", 3.0)?;
        s.update_reply(b, "傘", true)?;
        let h = s.recent_history("v", 12)?;
        let texts: Vec<&str> = h.iter().map(|m| m.content.as_str()).collect();
        assert_eq!(texts, ["おはよう", "おはよー", "今日は雨", "傘"]);
        assert_eq!(s.recent_history("v", 1)?.len(), 2, "新しい 1 往復だけ");
        s.delete_exchange(a)?;
        assert_eq!(s.count_exchanges("v")?, 1);
        Ok(())
    }

    #[test]
    fn reopen_keeps_data_and_rejects_foreign_db() -> Result<()> {
        let (d, s) = store()?;
        s.add_exchange("v", "a", "b", 1.0)?;
        let path = s.path().to_path_buf();
        drop(s);
        assert_eq!(Store::open(&path)?.count_exchanges("v")?, 1);
        let other = d.path().join("other.sqlite3");
        Connection::open(&other)?.execute_batch("CREATE TABLE t (x);")?;
        assert!(Store::open(&other).is_err(), "koewa の DB でないものは開かない");
        Ok(())
    }

    #[test]
    fn backup_has_the_rows_and_a_unique_name() -> Result<()> {
        let (_d, s) = store()?;
        s.add_exchange("v", "a", "b", 1.0)?;
        let b1 = s.backup("test")?;
        let b2 = s.backup("test")?;
        assert_ne!(b1, b2);
        assert!(b1.to_string_lossy().contains(".bak-") && b1.to_string_lossy().ends_with("-test"));
        assert_eq!(Store::open(&b1)?.count_exchanges("v")?, 1);
        Ok(())
    }

    #[test]
    fn migrates_v1_with_a_backup_and_marks_old_exchanges() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join(DB_NAME);
        {
            let c = Connection::open(&path)?;
            c.execute_batch(&format!("{SCHEMA_V1} PRAGMA user_version = 1;"))?;
            c.execute("INSERT INTO exchanges (voice, user_text, reply, created_at) VALUES ('v', 'a', 'b', 1.0)", [])?;
        }
        let s = Store::open(&path)?;
        assert_eq!(s.version()?, SCHEMA_VERSION);
        assert_eq!(s.count_pending("v")?, 0, "それまでの往復は整理済み");
        s.add_exchange("v", "c", "d", 2.0)?;
        assert_eq!(s.pending_turns("v", 8)?.len(), 1);
        let baks: Vec<_> = std::fs::read_dir(dir.path())?.flatten().filter(|e| e.file_name().to_string_lossy().contains("schema-v1")).collect();
        assert_eq!(baks.len(), 1, "移す前のバックアップ");
        Ok(())
    }

    #[test]
    fn migrates_v2_with_a_backup_and_keeps_the_memory() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join(DB_NAME);
        {
            let c = Connection::open(&path)?;
            c.execute_batch(&format!("{SCHEMA_V1} {SCHEMA_V2} PRAGMA user_version = 2;"))?;
            c.execute("INSERT INTO facts (voice, kind, text, created_at) VALUES ('v', 'fact', '猫が好き', 1.0)", [])?;
        }
        let s = Store::open(&path)?;
        assert_eq!(s.version()?, SCHEMA_VERSION);
        assert_eq!(s.memory("v")?.facts, vec!["猫が好き".to_string()]);
        s.save_psyche("v", "{}", 1.0)?;
        let baks = std::fs::read_dir(dir.path())?.flatten().filter(|e| e.file_name().to_string_lossy().contains("schema-v2")).count();
        assert_eq!(baks, 1, "移す前のバックアップ");
        Ok(())
    }

    #[test]
    fn migrates_v3_to_v4_with_a_backup() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join(DB_NAME);
        {
            let c = Connection::open(&path)?;
            c.execute_batch(&format!("{SCHEMA_V1} {SCHEMA_V2} {SCHEMA_V3} PRAGMA user_version = 3;"))?;
            c.execute("INSERT INTO exchanges (voice, user_text, reply, created_at) VALUES ('v', 'a', 'b', 1.0)", [])?;
        }
        let s = Store::open(&path)?;
        assert_eq!(s.version()?, SCHEMA_VERSION);
        assert_eq!(s.count_exchanges("v")?, 1, "往復は残る");
        let baks = std::fs::read_dir(dir.path())?.flatten().filter(|e| e.file_name().to_string_lossy().contains("schema-v3")).count();
        assert_eq!(baks, 1, "移す前のバックアップ");
        Ok(())
    }

    #[test]
    fn migrates_v4_to_v5_with_a_backup() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join(DB_NAME);
        {
            let c = Connection::open(&path)?;
            c.execute_batch(&format!("{SCHEMA_V1} {SCHEMA_V2} {SCHEMA_V3} {SCHEMA_V4} PRAGMA user_version = 4;"))?;
            c.execute("INSERT INTO exchanges (voice, user_text, reply, created_at) VALUES ('v', 'a', 'b', 1.0)", [])?;
        }
        let s = Store::open(&path)?;
        assert_eq!(s.version()?, SCHEMA_VERSION);
        assert_eq!(s.count_pending_concepts("v")?, 1, "往復は残り、概念はまだ取り出していない");
        let baks = std::fs::read_dir(dir.path())?.flatten().filter(|e| e.file_name().to_string_lossy().contains("schema-v4")).count();
        assert_eq!(baks, 1, "移す前のバックアップ");
        Ok(())
    }

    #[test]
    fn migrates_v5_to_v6_keeping_facts_fresh_and_the_summary_as_a_chapter() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join(DB_NAME);
        {
            let c = Connection::open(&path)?;
            c.execute_batch(&format!("{SCHEMA_V1} {SCHEMA_V2} {SCHEMA_V3} {SCHEMA_V4} {} PRAGMA user_version = 5;", concepts::SCHEMA_V5))?;
            c.execute("INSERT INTO facts (voice, kind, text, created_at) VALUES ('v', 'fact', '11/1（土）: 猫が好き', 0.0)", [])?;
            c.execute("INSERT INTO companions (voice, profile, summary, updated_at) VALUES ('v', '', '猫の話をした。', 1.0)", [])?;
        }
        let s = Store::open(&path)?;
        assert_eq!(s.version()?, SCHEMA_VERSION);
        assert_eq!(s.memory("v")?.facts, ["11/1（土）: 猫が好き"], "今ある記憶は今覚えたとみなす（いきなり薄れない）");
        assert_eq!(s.summary_chapters("v")?.len(), 1, "今のあらすじは章の 1 件になる");
        assert_eq!(s.memory("v")?.summary, "猫の話をした。");
        let baks = std::fs::read_dir(dir.path())?.flatten().filter(|e| e.file_name().to_string_lossy().contains("schema-v5")).count();
        assert_eq!(baks, 1, "移す前のバックアップ");
        Ok(())
    }

    #[test]
    fn embeddings_track_pending_items_and_follow_the_source_rows() -> Result<()> {
        let (_d, s) = store()?;
        let m = "ruri:1";
        let x1 = s.add_exchange("v", "猫を飼ってる", "いいね", 1.0)?;
        let x2 = s.add_exchange("v", "パスワードは1234", "覚えないよ", 2.0)?;
        s.add_exchange("other", "別の声", "うん", 3.0)?;
        s.conn.execute("INSERT INTO facts (voice, kind, text, created_at) VALUES ('v', 'fact', 'ユーザーは猫を飼っている', 1.0)", [])?;
        s.conn.execute("INSERT INTO facts (voice, kind, text, created_at) VALUES ('', 'explicit', '誕生日は5月', 1.0)", [])?;
        s.conn.execute("INSERT INTO facts (voice, kind, text, created_at) VALUES ('', 'user', '東京に住んでいる', 1.0)", [])?;
        let pending = s.pending_embeddings(m, "v", 10)?;
        let kinds: Vec<(ItemKind, String)> = pending.iter().map(|p| (p.kind, p.text.clone())).collect();
        assert_eq!(
            kinds,
            vec![
                (ItemKind::Fact, "誕生日は5月".to_string()),
                (ItemKind::Fact, "ユーザーは猫を飼っている".to_string()),
                (ItemKind::Exchange, "パスワードは1234\n覚えないよ".to_string()),
                (ItemKind::Exchange, "猫を飼ってる\nいいね".to_string()),
            ],
            "声の facts・頼まれた記憶・声の往復（新しい順）。基本情報と別の声は入れない"
        );
        assert_eq!(s.pending_embeddings(m, "v", 1)?.len(), 1, "上限");
        let fact_id = pending[1].id;
        s.put_embedding((ItemKind::Fact, fact_id), m, Some(&[0.6, 0.8]))?;
        s.put_embedding((ItemKind::Exchange, x1), m, Some(&[1.0, 0.0]))?;
        s.put_embedding((ItemKind::Exchange, x2), m, None)?;
        assert_eq!(s.pending_embeddings(m, "v", 10)?.len(), 1, "入れない印も済みに数える");
        assert_eq!(s.pending_embeddings("other-model", "v", 10)?.len(), 4, "モデルが違えば作り直す");
        let mut got = s.embeddings(m, "v")?;
        got.sort_by_key(|(k, _)| (k.0.as_str(), k.1));
        assert_eq!(got, vec![((ItemKind::Exchange, x1), vec![1.0, 0.0]), ((ItemKind::Fact, fact_id), vec![0.6, 0.8])], "入れない印は返さない");
        // 返答を書き換えたらベクトルも作り直す
        s.update_reply(x1, "いいね、何匹？", false)?;
        assert!(s.pending_embeddings(m, "v", 10)?.iter().any(|p| p.id == x1 && p.kind == ItemKind::Exchange));
        assert_eq!(s.item_text((ItemKind::Exchange, x1))?.as_deref(), Some("猫を飼ってる\nいいね、何匹？"));
        assert_eq!(s.item_text((ItemKind::Fact, fact_id))?.as_deref(), Some("ユーザーは猫を飼っている"));
        // 本体が消えたら、ベクトルも消える。前のモデルのベクトルも消える
        s.put_embedding((ItemKind::Exchange, x1), "old-model", Some(&[1.0]))?;
        s.delete_exchange(x2)?;
        s.conn.execute("DELETE FROM facts WHERE id = ?1", [fact_id])?;
        assert_eq!(s.drop_stale_embeddings(m)?, 3);
        assert_eq!(s.item_text((ItemKind::Fact, fact_id))?, None);
        assert!(s.embeddings(m, "v")?.is_empty());
        assert_eq!(s.fact_texts(&[fact_id])?, Vec::<(i64, String)>::new());
        let rows = s.exchanges_by_ids(&[x1])?;
        assert_eq!((rows[0].user_text.as_str(), rows[0].reply.as_str()), ("猫を飼ってる", "いいね、何匹？"));
        assert_eq!(s.recent_exchange_ids("v", 5)?, vec![x1]);
        Ok(())
    }

    #[test]
    fn save_glean_writes_memory_once_a_day_backup() -> Result<()> {
        let (_d, mut s) = store()?;
        let id = s.add_exchange("v", "俺は健太", "よろしく", 1.0)?;
        let p = Profile { ai_name: "あめめ".into(), ..Profile::default() };
        let mut st = s.memory_state("v", &p)?;
        assert_eq!((st.ai_name.as_str(), st.facts.len()), ("あめめ", 0));
        st.facts = vec!["11/28（土）: ユーザーは健太".into()];
        st.user_facts = vec!["ユーザーは東京に住んでいる".into()];
        st.user_name = "健太".into();
        st.summary = "名前を聞いた。".into();
        let before = s.memory_state("v", &p)?;
        let none = Learned { now: now_secs(), ..Learned::default() };
        assert!(s.save_glean("v", &before, &before.clone(), &[], &none)?.is_some(), "その日の最初はバックアップする");
        assert!(s.profile("v")?.is_none(), "名前が変わらなければ、既定の人格を書かない");
        let learned = Learned { summary_added: "名前を聞いた。".into(), period: "2026-11".into(), ..none.clone() };
        assert!(s.save_glean("v", &before, &st, &[id], &learned)?.is_none(), "2 回目はしない");
        let m = s.memory("v")?;
        assert_eq!((m.facts.len(), m.user_facts.len(), m.summary.as_str()), (1, 1, "名前を聞いた。"));
        assert_eq!(s.summary_chapters("v")?, [("2026-11".to_string(), 1)], "書き足した文は月の章にも残る");
        // 無くなった記憶は消さずに保管し、普段の候補から外す
        let mut next = st.clone();
        next.facts.clear();
        s.save_glean("v", &st, &next, &[], &none)?;
        assert!(s.memory("v")?.facts.is_empty());
        let kept: i64 = s.conn.query_row("SELECT COUNT(*) FROM facts WHERE archived_at IS NOT NULL", [], |r| r.get(0))?;
        assert_eq!(kept, 1);
        assert_eq!(s.profile("v")?.expect("profile").user_name, "健太");
        assert_eq!(s.count_pending("v")?, 0);
        Ok(())
    }

    #[test]
    fn memory_and_profile() -> Result<()> {
        let (_d, mut s) = store()?;
        assert!(s.profile("v")?.is_none());
        let row = |voice: &str, text: &str, at: f64| FactRow { voice: voice.into(), text: text.into(), created_at: at };
        let tx = s.transaction()?;
        let p = Profile { ai_name: "あめめ".into(), ..Profile::default() };
        set_companion(&tx, "v", &p, "あらすじ", 1.0)?;
        replace_facts(&tx, &["v"], FactKind::Fact, &[row("v", "猫を飼っている", 2.0), row("v", "辛いのが好き", 1.0)], "t")?;
        replace_facts(&tx, &[SHARED_VOICE], FactKind::User, &[row("", "東京に住んでいる", 1.0)], "t")?;
        replace_facts(&tx, &["v", "w", SHARED_VOICE], FactKind::Explicit, &[row("w", "別の声の", 1.0), row("", "共通の", 1.0)], "t")?;
        set_kv(&tx, KV_USER_NAME, "けんた")?;
        tx.commit()?;
        let m = s.memory("v")?;
        assert_eq!(m.facts, ["辛いのが好き", "猫を飼っている", "共通の"]);
        assert_eq!(m.summary, "あらすじ");
        assert_eq!(m.user_facts, ["東京に住んでいる"]);
        let got = s.profile("v")?.expect("profile");
        assert_eq!(got.ai_name, "あめめ");
        assert_eq!(got.user_name, "けんた");
        // 置き換えると前のものは消える
        let tx = s.transaction()?;
        replace_facts(&tx, &["v"], FactKind::Fact, &[row("v", "新しい", 3.0)], "t")?;
        tx.commit()?;
        assert_eq!(s.memory("v")?.facts, ["新しい", "共通の"]);
        Ok(())
    }
}
