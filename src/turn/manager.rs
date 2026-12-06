//! 会話のターンの状態（koewa-suite の voice_suite/stt/turn_manager.py から、規則で決める部分を移した）。
//! 区切り器の「音の区切り」と、相手の「話し終わり（ターン）」を分ける。短い間（「今日の……天気教えて」）では確定しない。
//!
//! ```text
//! Idle ─発話─▶ Listening ─間─▶ Holding ─続き─▶ Listening
//!                              └─無音がしきい値を超えた─▶ Committed ─生成開始─▶ Thinking ─鳴らし始め─▶ Speaking ─終わり─▶ Idle
//! Committed / Thinking で話し始めた（返事はまだ聞こえていない）→ 生成を捨て、確定した音声を引き継いで Listening（言い足し）
//! Speaking で確かな発話（割り込みが有効）→ Interrupted → 新しいターンの Listening
//! ```
//! 確定に要る無音は、途中の文字起こしの末尾で決める: 言い切り 0.35 秒・どちらとも言えない 0.6 秒・言いかけ 2.4 秒。25 秒を超えたら 0.6 秒まで。
//! 言いかけは koewa-suite の 1.4 秒より長い（考えながら話して 1.4 秒を超えて止まり、AI が割って入った。2026-11-29 のユーザの会話）。
//! 最後の声までの文字起こしがまだ無ければ、届くまで 1.4 秒まで待つ（koewa-core だけ。koewa-suite は 0.6 秒で確定する。
//! 間の文字起こしが届く前に 0.6 秒で確定し、あとで言いかけと分かって言い足しになることが 8 分で 8 回あった）。
//!
//! 音・GPU・スレッドは持たない純粋な状態機械。時刻はすべて引数（秒）で受け取るので、テストは時刻を進めるだけでよい。
//! 移していないもの: 学習した推定器（TurnStateEstimator）とその入力（音量の列・再開の回数）、相づちの回り込みの扱い、
//! 重なりの柔らかい割り込み、計測用の印（marks）、言い足しの連鎖（continues。直前の 1 つだけ merged_from に持つ）。

use super::endpoint::{Completeness, Endpointer};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TurnState {
    Idle,
    Listening,
    Holding,
    Committed,
    Thinking,
    Speaking,
    Interrupted,
}

impl TurnState {
    /// 相手の番が開いている
    pub fn is_open(self) -> bool {
        matches!(self, TurnState::Listening | TurnState::Holding)
    }
    /// 確定したが、返事はまだ聞こえていない（ここで話し始めたら言い足し）
    pub fn is_unanswered(self) -> bool {
        matches!(self, TurnState::Committed | TurnState::Thinking)
    }
}

/// ターンの確定のしきい値（秒）。無音はどれも最後に声があったブロックから数える
#[derive(Debug, Clone, PartialEq)]
pub struct TurnConfig {
    /// これだけ黙ったら「間」。文字起こしを取り、言い終わりかを見始める
    pub pause_sec: f64,
    /// 言い切りなら、この無音で確定する
    pub early_commit_sec: f64,
    /// どちらとも言えない・文字起こしが無いとき
    pub commit_sec: f64,
    /// 言いかけなら、ここまで続きを待つ
    pub hold_sec: f64,
    /// 最後の声までの文字起こしが無いとき、届くまでここまで待つ（声が min_voiced_sec 未満なら commit_sec）
    pub transcript_wait_sec: f64,
    /// 話している最中の途中の文字起こしの間隔と、走らせる条件
    pub partial_interval_sec: f64,
    pub partial_min_new_sec: f64,
    pub partial_min_audio_sec: f64,
    /// 声のあるブロックがこれだけ溜まるまで、文字起こしを走らせない（物音や息で Whisper を回さない）
    pub min_voiced_sec: f64,
    pub block_sec: f64,
    /// ターンがこれより長くなったら、言いかけでも commit_sec で確定する（Whisper の窓は 30 秒）
    pub max_turn_sec: f64,
}

impl Default for TurnConfig {
    fn default() -> Self {
        Self {
            pause_sec: 0.25,
            early_commit_sec: 0.35,
            commit_sec: 0.60,
            hold_sec: 2.40,
            transcript_wait_sec: 1.40,
            partial_interval_sec: 0.60,
            partial_min_new_sec: 0.50,
            partial_min_audio_sec: 0.80,
            min_voiced_sec: 0.18,
            block_sec: 0.032,
            max_turn_sec: 25.0,
        }
    }
}

/// ターンの音声のある時点までの文字起こし
#[derive(Debug, Clone, PartialEq)]
pub struct Transcript {
    pub text: String,
    /// その音声の最後のブロックの時刻
    pub audio_until: f64,
    /// 確定用と同じ品質（そのまま確定の結果に使える）
    pub final_: bool,
}

#[derive(Debug, Clone)]
pub struct Turn<P> {
    pub id: u64,
    pub started_at: f64,
    pub last_voice_at: f64,
    /// 閉じた音声の区間
    pub pieces: Vec<P>,
    pub partial: Option<Transcript>,
    pub decode: Option<Transcript>,
    pub last_partial_at: f64,
    pub partial_count: usize,
    pub voiced_sec: f64,
    pub held: bool,
    pub committed_at: Option<f64>,
    /// 確定のとき開いていた区間も使った（その区間が後で閉じたら、確定したターンのもの）
    pub consumed_open: bool,
    /// 言い足しで引き継いだ前のターン
    pub merged_from: Option<u64>,
    /// AI の返答を遮って始まったターン
    pub barged_in: bool,
    /// 割り込みを見つけた時刻（新しい返答の最初の音までを測る起点）
    pub barge_in_at: Option<f64>,
}

impl<P> Turn<P> {
    fn new(id: u64, now: f64, pieces: Vec<P>, merged_from: Option<u64>) -> Self {
        Self {
            id,
            started_at: now,
            last_voice_at: now,
            pieces,
            partial: None,
            decode: None,
            last_partial_at: f64::NEG_INFINITY,
            partial_count: 0,
            voiced_sec: 0.0,
            held: false,
            committed_at: None,
            consumed_open: false,
            merged_from,
            barged_in: false,
            barge_in_at: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecisionKind {
    None,
    Listen,
    Hold,
    Commit,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Decision {
    pub kind: DecisionKind,
    pub completeness: Completeness,
    pub silence: f64,
    pub threshold: Option<f64>,
}

impl Decision {
    fn none() -> Self {
        Self { kind: DecisionKind::None, completeness: Completeness::Unknown, silence: 0.0, threshold: None }
    }
}

/// 1 ブロックぶんの区切り器と再生の状態
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Block {
    /// 区間が開いている
    pub in_speech: bool,
    /// 区間の中で声のあるブロック
    pub voiced: bool,
    /// 割り込みの判定器が「確かな発話」と認めた瞬間（区間に 1 回）
    pub reliable: bool,
    /// AI の声が鳴っている（マイクに回り込みうる）
    pub playing: bool,
    /// 割り込みを受け付ける
    pub barge_in: bool,
    /// 読み上げの音がもう出ている（合成中で、まだ鳴っていなければ false）
    pub audible: bool,
}

/// on_block が呼び出し側に頼む操作
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    /// 読み上げを止める（新しいターンが始まった）
    Interrupt,
    /// 作っている返答を捨てる（言い足し）
    CancelGeneration,
}

pub struct TurnManager<P> {
    pub cfg: TurnConfig,
    endpointer: Endpointer,
    pub state: TurnState,
    pub turn: Option<Turn<P>>,
    next_turn_id: u64,
    next_generation_id: u64,
    /// 生きている（鳴らしてよい）生成
    pub generation_id: Option<u64>,
    in_speech: bool,
    /// いま開いている区間がどのターンのものか
    open_owner: Option<u64>,
    /// 直近に割り込まれたターン
    pub interrupted: Option<Turn<P>>,
    /// 状態の移り変わり（ログ用。直近だけ）
    pub transitions: Vec<(f64, TurnState)>,
}

/// transitions に残す数
const TRANSITIONS_KEPT: usize = 64;
/// 声の長さを比べるときの丸めの許し（秒）
const VOICED_EPS: f64 = 1e-9;

impl<P: Clone> TurnManager<P> {
    pub fn new(cfg: TurnConfig) -> Self {
        Self {
            cfg,
            endpointer: Endpointer::new(),
            state: TurnState::Idle,
            turn: None,
            next_turn_id: 0,
            next_generation_id: 0,
            generation_id: None,
            in_speech: false,
            open_owner: None,
            interrupted: None,
            transitions: Vec::new(),
        }
    }

    pub fn silence(&self, now: f64) -> f64 {
        self.turn.as_ref().map_or(0.0, |t| (now - t.last_voice_at).max(0.0))
    }

    pub fn turn_id(&self) -> Option<u64> {
        self.turn.as_ref().map(|t| t.id)
    }

    pub fn is_current_turn(&self, id: u64) -> bool {
        self.turn_id() == Some(id)
    }

    pub fn is_current(&self, generation: u64) -> bool {
        self.generation_id == Some(generation)
    }

    /// いま開いている区間が、相手の番のものか
    pub fn owns_open_segment(&self) -> bool {
        self.turn.is_some() && self.open_owner == self.turn_id() && self.state.is_open()
    }

    // ── マイク（ブロックごと） ─────────────────────────────────────

    /// 1 ブロックぶんの区切り器の状態を受け取る。頼みたい操作を返す
    pub fn on_block(&mut self, now: f64, b: Block) -> Vec<Action> {
        let Block { in_speech, voiced, reliable, playing, barge_in, audible } = b;
        let mut actions = Vec::new();
        let was = self.in_speech;
        self.in_speech = in_speech;
        if was && !in_speech {
            self.segment_ended_without_audio(now);
        }
        if in_speech && !was {
            self.segment_opened(now, playing);
        }
        if in_speech && voiced {
            actions.extend(self.voice(now));
        }
        if in_speech && reliable {
            actions.extend(self.reliable(now, playing, barge_in, audible));
        }
        actions
    }

    /// 区切り器が区間を閉じた（on_block より先に呼ぶ）。ターンに入れたら true
    pub fn segment_closed(&mut self, piece: P) -> bool {
        let owner = self.open_owner.take();
        match self.turn.as_mut() {
            Some(t) if owner == Some(t.id) => {
                t.pieces.push(piece);
                true
            }
            // 誰のものでもない区間（読み上げの回り込み・確かめていない物音）
            _ => false,
        }
    }

    fn segment_ended_without_audio(&mut self, now: f64) {
        self.open_owner = None;
        // 区間が短すぎて捨てられたなら、声の無いターンも捨てる
        if self.state.is_open()
            && let Some(t) = &self.turn
            && t.pieces.is_empty()
            && t.committed_at.is_none()
        {
            tracing::debug!("ターン {}: 短すぎる音だけなので捨てる", t.id);
            self.turn = None;
            self.set(TurnState::Idle, now);
        }
    }

    fn segment_opened(&mut self, now: f64, playing: bool) {
        if self.state.is_open() && self.turn.is_some() {
            self.open_owner = self.turn_id(); // 間のあとの続き
            return;
        }
        if self.state == TurnState::Idle && !playing {
            self.new_turn(now, Vec::new(), None);
            return;
        }
        // 返答の準備中・読み上げ中に始まった区間は、確かな発話と分かるまで誰のものでもない
        self.open_owner = None;
    }

    fn voice(&mut self, now: f64) -> Vec<Action> {
        let block = self.cfg.block_sec;
        let state = self.state;
        let owner = self.open_owner;
        let Some(t) = self.turn.as_mut() else { return Vec::new() };
        if owner != Some(t.id) {
            return Vec::new();
        }
        if state.is_open() {
            t.last_voice_at = now;
            t.voiced_sec += block;
            if state == TurnState::Holding {
                self.set(TurnState::Listening, now);
            }
            return Vec::new();
        }
        if state.is_unanswered() && t.consumed_open {
            // 早めに確定した区間の中で声が戻った: 言い終わっていなかった
            return self.reopen(now);
        }
        Vec::new()
    }

    fn reliable(&mut self, now: f64, playing: bool, barge_in: bool, audible: bool) -> Vec<Action> {
        if self.open_owner.is_some() {
            return Vec::new(); // もうどこかのターンの声
        }
        if self.state.is_unanswered() && !playing {
            return self.reopen(now);
        }
        if self.state == TurnState::Speaking && !audible {
            // 読み上げを始めたがまだ音が出ていない: 返事は聞こえていないので言い足し。合成中の読み上げは止める
            let Some(old) = self.reopen_turn(now) else { return Vec::new() };
            self.interrupted = Some(old);
            return vec![Action::CancelGeneration, Action::Interrupt];
        }
        if self.state == TurnState::Speaking || playing {
            if !barge_in {
                return Vec::new(); // 割り込み無効: AI の声の回り込みとみなす
            }
            self.interrupt(now);
            return vec![Action::Interrupt];
        }
        if self.state == TurnState::Idle {
            self.new_turn(now, Vec::new(), None); // 鳴り終わったあとも続いていた発話
        }
        Vec::new()
    }

    fn new_turn(&mut self, now: f64, pieces: Vec<P>, merged_from: Option<u64>) {
        self.next_turn_id += 1;
        self.turn = Some(Turn::new(self.next_turn_id, now, pieces, merged_from));
        self.open_owner = Some(self.next_turn_id);
        self.set(TurnState::Listening, now);
    }

    /// 返事を聞く前に話し始めた: 生成を捨て、確定した音声を新しいターンへ引き継ぐ
    fn reopen(&mut self, now: f64) -> Vec<Action> {
        match self.reopen_turn(now) {
            Some(_) => vec![Action::CancelGeneration],
            None => Vec::new(),
        }
    }

    /// reopen の本体。前のターン（音声は新しいターンへ移したあと）を返す
    fn reopen_turn(&mut self, now: f64) -> Option<Turn<P>> {
        let mut old = self.turn.take()?;
        self.generation_id = None;
        tracing::debug!("ターン {}: 返答を捨てて言い足しを待つ", old.id);
        self.new_turn(now, std::mem::take(&mut old.pieces), Some(old.id));
        if old.barged_in
            && let Some(t) = self.turn.as_mut()
        {
            // 割り込みの言い足しは、続きも割り込みのターン
            t.barged_in = true;
            t.barge_in_at = old.barge_in_at;
        }
        Some(old)
    }

    fn interrupt(&mut self, now: f64) {
        self.generation_id = None;
        self.interrupted = self.turn.take();
        self.set(TurnState::Interrupted, now);
        self.new_turn(now, Vec::new(), None);
        if let Some(t) = self.turn.as_mut() {
            t.barged_in = true;
            t.barge_in_at = Some(now);
        }
    }

    // ── 話し終わりの判定（数十 ms ごと） ─────────────────────────────

    /// 最後の声までを含む文字起こし（確定用を優先）
    pub fn best_transcript(&self) -> Option<&Transcript> {
        let t = self.turn.as_ref()?;
        [t.decode.as_ref(), t.partial.as_ref()].into_iter().flatten().find(|x| x.audio_until >= t.last_voice_at)
    }

    /// 文字起こしが言い切りか・言いかけか（確定の判定と同じ規則）
    pub fn completeness(&self, text: &str) -> Completeness {
        self.endpointer.judge(text)
    }

    pub fn tick(&mut self, now: f64) -> Decision {
        if self.turn.is_none() || !self.state.is_open() {
            return Decision::none();
        }
        let silence = self.silence(now);
        if silence < self.cfg.pause_sec {
            if self.state == TurnState::Holding {
                self.set(TurnState::Listening, now);
            }
            return Decision { kind: DecisionKind::Listen, completeness: Completeness::Unknown, silence, threshold: None };
        }
        let transcript = self.best_transcript();
        let completeness = transcript.map_or(Completeness::Unknown, |t| self.endpointer.judge(&t.text));
        // 声はあるのに、まだ最後の声まで文字起こしできていない（間の文字起こしを待つ）
        let waiting = transcript.is_none() && self.turn.as_ref().is_some_and(|t| self.enough_voice(t));
        let started = self.turn.as_ref().map_or(now, |t| t.started_at);
        let legacy = match completeness {
            Completeness::Complete => self.cfg.early_commit_sec,
            Completeness::Incomplete => self.cfg.hold_sec,
            _ if waiting => self.cfg.transcript_wait_sec,
            _ => self.cfg.commit_sec,
        };
        let threshold = if now - started >= self.cfg.max_turn_sec { legacy.min(self.cfg.commit_sec) } else { legacy };
        if silence >= threshold {
            return Decision { kind: DecisionKind::Commit, completeness, silence, threshold: Some(threshold) };
        }
        if self.state != TurnState::Holding {
            self.set(TurnState::Holding, now);
        }
        if completeness == Completeness::Incomplete
            && let Some(t) = self.turn.as_mut()
        {
            t.held = true;
        }
        Decision { kind: DecisionKind::Hold, completeness, silence, threshold: Some(threshold) }
    }

    fn enough_voice(&self, t: &Turn<P>) -> bool {
        t.voiced_sec + VOICED_EPS >= self.cfg.min_voiced_sec
    }

    /// 話している最中で、前の途中の文字起こしから十分に音が増えたか
    pub fn wants_partial(&self, now: f64) -> bool {
        let Some(t) = &self.turn else { return false };
        if self.state != TurnState::Listening || self.silence(now) >= self.cfg.pause_sec {
            return false;
        }
        if now - t.started_at < self.cfg.partial_min_audio_sec || !self.enough_voice(t) {
            return false;
        }
        if now - t.last_partial_at < self.cfg.partial_interval_sec {
            return false;
        }
        let covered = t.partial.as_ref().map_or(t.started_at, |p| p.audio_until);
        now - covered >= self.cfg.partial_min_new_sec
    }

    /// 間に入ったのに、最後の声までの確定用の文字起こしがまだ無いか
    pub fn wants_decode(&self, now: f64) -> bool {
        let Some(t) = &self.turn else { return false };
        if !self.state.is_open() || self.silence(now) < self.cfg.pause_sec {
            return false;
        }
        if !self.enough_voice(t) || self.reusable_transcript().is_some() {
            return false; // 物音だけ / 途中の文字起こしがそのまま使える
        }
        t.decode.as_ref().is_none_or(|d| d.audio_until < t.last_voice_at)
    }

    pub fn partial_done(&mut self, now: f64, turn_id: u64, tr: Transcript) {
        if let Some(t) = self.turn.as_mut().filter(|t| t.id == turn_id) {
            t.last_partial_at = now;
            t.partial = Some(tr);
            t.partial_count += 1;
        }
    }

    pub fn decode_done(&mut self, turn_id: u64, tr: Transcript) {
        if let Some(t) = self.turn.as_mut().filter(|t| t.id == turn_id) {
            t.decode = Some(tr);
            t.partial_count += 1;
        }
    }

    /// 最後の声まで含む、確定用と同じ品質の文字起こし
    pub fn reusable_transcript(&self) -> Option<&Transcript> {
        let t = self.turn.as_ref()?;
        [t.decode.as_ref(), t.partial.as_ref()].into_iter().flatten().find(|x| x.final_ && x.audio_until >= t.last_voice_at)
    }

    // ── 確定から返答まで ───────────────────────────────────────────

    /// 確定する（tick が Commit を返したら呼ぶ）
    pub fn commit(&mut self, now: f64) -> Option<&Turn<P>> {
        if !self.state.is_open() {
            return None;
        }
        let owns = self.open_owner == self.turn_id();
        let t = self.turn.as_mut()?;
        t.committed_at = Some(now);
        t.consumed_open = owns;
        self.set(TurnState::Committed, now);
        self.turn.as_ref()
    }

    /// 確定したが中身が無かった（雑音・幻覚）
    pub fn drop_turn(&mut self, now: f64, turn_id: u64) {
        if self.is_current_turn(turn_id) && self.state == TurnState::Committed {
            self.set(TurnState::Idle, now);
        }
    }

    pub fn begin_generation(&mut self, now: f64, turn_id: u64) -> Option<u64> {
        if !self.is_current_turn(turn_id) || self.state != TurnState::Committed {
            return None;
        }
        self.next_generation_id += 1;
        self.generation_id = Some(self.next_generation_id);
        self.set(TurnState::Thinking, now);
        self.generation_id
    }

    /// 返答を鳴らし始めてよいか。よければ Speaking へ（以後の発話は割り込み）
    pub fn begin_speaking(&mut self, now: f64, generation: u64) -> bool {
        if !self.is_current(generation) || self.state != TurnState::Thinking {
            return false;
        }
        self.set(TurnState::Speaking, now);
        true
    }

    pub fn finish_generation(&mut self, now: f64, generation: u64) {
        if self.is_current(generation) {
            self.generation_id = None;
            if matches!(self.state, TurnState::Thinking | TurnState::Speaking) {
                self.set(TurnState::Idle, now);
            }
        }
    }

    pub fn reset(&mut self, now: f64) {
        self.generation_id = None;
        self.turn = None;
        self.open_owner = None;
        self.set(TurnState::Idle, now);
    }

    fn set(&mut self, state: TurnState, now: f64) {
        if state != self.state {
            self.transitions.push((now, state));
            let n = self.transitions.len();
            if n > TRANSITIONS_KEPT {
                self.transitions.drain(..n - TRANSITIONS_KEPT);
            }
        }
        self.state = state;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const B: f64 = 0.032;

    /// 区切り器の代わり: [from, to) の間「声あり」でブロックを流す
    fn speak(m: &mut TurnManager<u32>, from: f64, to: f64) -> Vec<Action> {
        let mut acts = Vec::new();
        let mut t = from;
        while t < to {
            acts.extend(m.on_block(t, Block { in_speech: true, voiced: true, reliable: false, playing: false, barge_in: true, audible: true }));
            t += B;
        }
        acts
    }

    fn close(m: &mut TurnManager<u32>, at: f64, piece: u32) {
        m.segment_closed(piece);
        m.on_block(at, Block { in_speech: false, voiced: false, reliable: false, playing: false, barge_in: true, audible: true });
    }

    fn tr(text: &str, until: f64) -> Transcript {
        Transcript { text: text.into(), audio_until: until, final_: true }
    }

    #[test]
    fn waits_longer_after_an_unfinished_phrase() {
        let mut m = TurnManager::new(TurnConfig::default());
        speak(&mut m, 0.0, 1.0);
        let last = m.turn.as_ref().unwrap().last_voice_at;
        m.decode_done(1, tr("今日の", last));
        // 言いかけ: 0.6 秒では確定せず待つ
        assert_eq!(m.tick(last + 0.6).kind, DecisionKind::Hold);
        assert_eq!(m.state, TurnState::Holding);
        // 考えながら話す間（1.4 秒を超える）も待つ
        assert_eq!(m.tick(last + 1.41).kind, DecisionKind::Hold);
        assert_eq!(m.tick(last + 2.41).kind, DecisionKind::Commit);
        // 言い切り: 0.35 秒で確定
        m.decode_done(1, tr("今日の天気教えて", last));
        assert_eq!(m.tick(last + 0.36).kind, DecisionKind::Commit);
        // 最後の声までの文字起こしが無ければ、届くまで待つ（1.4 秒まで）。届いたらその判定で
        let mut m = TurnManager::new(TurnConfig::default());
        speak(&mut m, 0.0, 1.0);
        let last = m.turn.as_ref().unwrap().last_voice_at;
        assert!(m.wants_decode(last + 0.3), "待つ間に間の文字起こしを頼む");
        // 最後の声まで届いていない文字起こしでは、まだ待つ
        m.decode_done(1, tr("それでいいです", last - 0.2));
        assert_eq!(m.tick(last + 0.61).kind, DecisionKind::Hold);
        assert_eq!(m.tick(last + 1.41).kind, DecisionKind::Commit);
        // 25 秒を超えたら待たない
        let mut m = TurnManager::new(TurnConfig::default());
        speak(&mut m, 0.0, 26.0);
        let last = m.turn.as_ref().unwrap().last_voice_at;
        assert_eq!(m.tick(last + 0.61).kind, DecisionKind::Commit);
        let mut m = TurnManager::new(TurnConfig::default());
        speak(&mut m, 0.0, 1.0);
        let last = m.turn.as_ref().unwrap().last_voice_at;
        assert_eq!(m.tick(last + 0.7).kind, DecisionKind::Hold);
        m.decode_done(1, tr("それでいいです", last));
        assert_eq!(m.tick(last + 0.71).kind, DecisionKind::Commit, "言い切りなら届いたらすぐ");
        // 声が短い（物音・息）なら待たない
        let mut m = TurnManager::new(TurnConfig::default());
        speak(&mut m, 0.0, 0.1);
        let last = m.turn.as_ref().unwrap().last_voice_at;
        assert_eq!(m.tick(last + 0.61).kind, DecisionKind::Commit);
    }

    #[test]
    fn speaking_again_before_the_reply_merges_the_turns() {
        let mut m = TurnManager::new(TurnConfig::default());
        speak(&mut m, 0.0, 1.0);
        close(&mut m, 1.6, 7);
        m.commit(1.7);
        let g = m.begin_generation(1.7, 1).unwrap();
        // 返事が鳴る前に話し始めた: 確かな発話で言い足し
        m.on_block(2.0, Block { in_speech: true, voiced: false, reliable: false, playing: false, barge_in: true, audible: true });
        let acts = m.on_block(2.3, Block { in_speech: true, voiced: true, reliable: true, playing: false, barge_in: true, audible: true });
        assert_eq!(acts, vec![Action::CancelGeneration]);
        assert!(!m.is_current(g));
        let t = m.turn.as_ref().unwrap();
        assert_eq!((t.id, t.merged_from, t.pieces.clone()), (2, Some(1), vec![7]));
        assert_eq!(m.state, TurnState::Listening);
    }

    #[test]
    fn barge_in_while_speaking_interrupts() {
        let mut m = TurnManager::new(TurnConfig::default());
        speak(&mut m, 0.0, 1.0);
        close(&mut m, 1.6, 1);
        m.commit(1.7);
        let g = m.begin_generation(1.7, 1).unwrap();
        assert!(m.begin_speaking(2.5, g));
        // 読み上げ中に開いた区間は、確かな発話になるまで誰のものでもない
        m.on_block(3.0, Block { in_speech: true, voiced: true, reliable: false, playing: true, barge_in: true, audible: true });
        assert_eq!(m.state, TurnState::Speaking);
        let acts = m.on_block(3.3, Block { in_speech: true, voiced: true, reliable: true, playing: true, barge_in: true, audible: true });
        assert_eq!(acts, vec![Action::Interrupt]);
        assert_eq!(m.state, TurnState::Listening);
        assert!(m.turn.as_ref().unwrap().barged_in);
        assert_eq!(m.interrupted.as_ref().unwrap().id, 1);
        // 割り込みが無効なら、回り込みとみなして何もしない
        let mut m = TurnManager::new(TurnConfig::default());
        speak(&mut m, 0.0, 1.0);
        close(&mut m, 1.6, 1);
        m.commit(1.7);
        let g = m.begin_generation(1.7, 1).unwrap();
        m.begin_speaking(2.5, g);
        m.on_block(3.0, Block { in_speech: true, voiced: true, reliable: false, playing: true, barge_in: false, audible: true });
        assert!(m.on_block(3.3, Block { in_speech: true, voiced: true, reliable: true, playing: true, barge_in: false, audible: true }).is_empty());
        assert_eq!(m.state, TurnState::Speaking);
    }

    #[test]
    fn a_click_does_not_leave_a_turn_behind() {
        let mut m: TurnManager<u32> = TurnManager::new(TurnConfig::default());
        m.on_block(0.0, Block { in_speech: true, voiced: true, reliable: false, playing: false, barge_in: true, audible: true });
        // 区切り器が短すぎて捨てた（segment_closed は呼ばれない）
        m.on_block(0.7, Block { in_speech: false, voiced: false, reliable: false, playing: false, barge_in: true, audible: true });
        assert_eq!(m.state, TurnState::Idle);
        assert!(m.turn.is_none());
    }

    #[test]
    fn voice_after_a_pause_resumes_listening() {
        let mut m = TurnManager::new(TurnConfig::default());
        speak(&mut m, 0.0, 1.0);
        assert_eq!(m.tick(1.4).kind, DecisionKind::Hold);
        assert_eq!(m.state, TurnState::Holding);
        // 間のあとで続きを話した（同じ区間のまま）
        speak(&mut m, 1.4, 1.6);
        assert_eq!(m.state, TurnState::Listening);
        assert_eq!(m.tick(1.7).kind, DecisionKind::Listen);
    }

    #[test]
    fn long_turns_commit_at_the_normal_silence() {
        let mut m = TurnManager::new(TurnConfig::default());
        speak(&mut m, 0.0, 26.0);
        let last = m.turn.as_ref().unwrap().last_voice_at;
        m.decode_done(1, tr("それで、", last));
        // 言いかけでも 25 秒を超えたら 0.6 秒で確定
        assert_eq!(m.tick(last + 0.61).kind, DecisionKind::Commit);
    }

    #[test]
    fn voice_returning_in_an_early_committed_segment_reopens() {
        let mut m = TurnManager::new(TurnConfig::default());
        speak(&mut m, 0.0, 1.0);
        // 区間が開いたまま確定した（早めの確定）
        m.commit(1.4);
        assert!(m.turn.as_ref().unwrap().consumed_open);
        m.begin_generation(1.4, 1).unwrap();
        // 同じ区間で声が戻った
        let acts = speak(&mut m, 1.5, 1.6);
        assert_eq!(acts, vec![Action::CancelGeneration]);
        assert_eq!(m.turn.as_ref().unwrap().merged_from, Some(1));
        assert_eq!(m.state, TurnState::Listening);
    }

    #[test]
    fn speaking_before_the_reply_is_heard_reopens_and_stops_synthesis() {
        let mut m = TurnManager::new(TurnConfig::default());
        speak(&mut m, 0.0, 1.0);
        close(&mut m, 1.6, 9);
        m.commit(1.7);
        let g = m.begin_generation(1.7, 1).unwrap();
        m.begin_speaking(2.0, g);
        m.on_block(2.1, Block { in_speech: true, voiced: true, reliable: false, playing: false, barge_in: true, audible: false });
        let acts = m.on_block(2.4, Block { in_speech: true, voiced: true, reliable: true, playing: false, barge_in: true, audible: false });
        assert_eq!(acts, vec![Action::CancelGeneration, Action::Interrupt]);
        assert_eq!(m.turn.as_ref().unwrap().pieces, vec![9], "音声は新しいターンへ移る");
        assert_eq!(m.interrupted.as_ref().unwrap().id, 1);
    }

    #[test]
    fn a_dropped_turn_lets_the_next_one_start() {
        let mut m = TurnManager::new(TurnConfig::default());
        speak(&mut m, 0.0, 1.0);
        close(&mut m, 1.6, 1);
        m.commit(1.7);
        m.drop_turn(1.8, 1);
        assert_eq!(m.state, TurnState::Idle);
        speak(&mut m, 3.0, 3.5);
        assert_eq!((m.state, m.turn_id()), (TurnState::Listening, Some(2)));
    }

    #[test]
    fn partial_transcripts_are_paced() {
        let mut m = TurnManager::new(TurnConfig::default());
        speak(&mut m, 0.0, 0.5);
        assert!(!m.wants_partial(0.5), "0.8 秒の音が溜まるまでは走らせない");
        speak(&mut m, 0.5, 1.0);
        assert!(m.wants_partial(0.99));
        m.partial_done(1.0, 1, Transcript { text: "えっと".into(), audio_until: 1.0, final_: false });
        speak(&mut m, 1.0, 1.4);
        assert!(!m.wants_partial(1.4), "0.6 秒の間隔を空ける");
        speak(&mut m, 1.4, 1.7);
        assert!(m.wants_partial(1.69));
    }
}
