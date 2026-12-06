//! 話者の声紋（#120）。スピーカーで鳴らしている間の割り込みを、ユーザ本人の声のときだけ確定するのに使う。
//! 声紋が無い間・鳴らしていない間は、これまでどおり 0.3 秒ぶんの声で確定する。
pub mod embed;
pub mod fbank;
pub mod gate;
pub mod voiceprint;

use std::path::Path;

use anyhow::Result;

use embed::{Embed, Embedder};
use gate::{Check, VoiceGate};
use voiceprint::Enroller;

/// 割り込みの確定に声紋を挟む
pub struct VoiceCheck<E: Embed = Embedder> {
    emb: E,
    enroller: Option<Enroller>,
    /// 区間が閉じるたびに登録のスレッドから取り直す
    print: Option<Vec<f32>>,
    gate: VoiceGate,
    /// 確定に要る声のブロックの数（barge_min_sec ぶん。本人と分からなかった区間を、鳴り終わってから数え直すのに使う）
    need: usize,
    /// 0.3 秒ぶんの声は溜まったが、まだ確定していない（声紋の結果を待つ）
    pending: bool,
    /// この区間は声紋で確かめる（鳴らしている間に声紋があった。鳴り終わっても、回り込みの余韻があるので確かめ続ける）
    gated: bool,
    /// この区間は 2.0 秒でも本人と分からなかった
    failed: bool,
    /// failed のあと、鳴り終わってから声と数えたブロック
    after: usize,
}

/// 1 ブロックの結果
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct Confirmed {
    /// 割り込み（など）に足る確かな発話になった
    pub reliable: bool,
    pub check: Option<Check>,
}

impl VoiceCheck<Embedder> {
    /// 照合のモデルを読み、登録のスレッドを始める（file は声紋を残すファイル。need は確定に要る声のブロックの数）
    pub fn start(model: &Path, file: &Path, need: usize) -> Result<Self> {
        let emb = Embedder::load(model)?;
        let enroller = Enroller::spawn(model.to_path_buf(), file.to_path_buf())?;
        Ok(Self::new(emb, Some(enroller), need))
    }
}

impl<E: Embed> VoiceCheck<E> {
    pub fn new(emb: E, enroller: Option<Enroller>, need: usize) -> Self {
        let print = enroller.as_ref().and_then(Enroller::print);
        Self { emb, enroller, print, gate: VoiceGate::default(), need: need.max(1), pending: false, gated: false, failed: false, after: 0 }
    }

    pub fn has_print(&self) -> bool {
        self.print.is_some()
    }

    /// 本人のものらしいターンの音（16 kHz）を声紋に足す（自分のスレッドで）
    pub fn enroll(&self, audio: Vec<f32>) {
        if let Some(e) = &self.enroller {
            e.offer(audio);
        }
    }

    /// 1 ブロックごとに呼ぶ。
    /// fired: BargeInDetector がこの区間で初めて足りたと言った。playing: AI の声が鳴っている（回り込みうる）。
    /// loud: このブロックを声と数えた。block: このブロックの音。
    /// 照合はこのスレッドで行う（1 回 6〜23 ms・1 区間に 3 回まで。マイクの音はその間溜まるだけで、欠けない）
    pub fn update(&mut self, speaking: bool, fired: bool, playing: bool, loud: bool, block: &[f32], rate: u32) -> Confirmed {
        if !speaking {
            self.pending = false;
            self.gated = false;
            self.failed = false;
            self.after = 0;
            self.gate.reset();
            if let Some(e) = &self.enroller {
                self.print = e.print();
            }
            return Confirmed::default();
        }
        self.pending |= fired;
        self.gated |= playing && self.print.is_some();
        let Some(print) = self.print.as_deref().filter(|_| self.gated) else {
            // 鳴らしている間に始まっていない・声紋が無い: これまでどおり
            let reliable = std::mem::take(&mut self.pending);
            return Confirmed { reliable, check: None };
        };
        if self.failed {
            // 本人と分からなかった区間でも、鳴り終わってからさらに 0.3 秒ぶんの声が続けば発話とみなす
            // （AI のあとも話し続けた本人の声を、区間が閉じるまで聞き落とさないため）
            if !playing && loud {
                self.after += 1;
                return Confirmed { reliable: self.after == self.need, check: None };
            }
            return Confirmed::default();
        }
        let t0 = std::time::Instant::now();
        let check = if loud { self.gate.push(block, rate, &mut self.emb, print) } else { None };
        if let Some(c) = check {
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            let verdict = match (c.pass, c.last) {
                (true, _) => "本人の声",
                (false, false) => "まだ分からない",
                (false, true) => "本人の声ではない（止めない）",
            };
            tracing::info!("声紋: 割り込みかもしれない声 {:.1} 秒・一致 {:+.2}（しきい値 {:+.2}）→ {verdict}（{ms:.0} ms）", c.sec, c.score, c.min_score);
            if !c.pass && c.last {
                self.failed = true;
                self.pending = false;
            }
        }
        let reliable = self.pending && self.gate.passed();
        if reliable {
            self.pending = false;
        }
        Confirmed { reliable, check }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 決まった一致を返す偽物
    struct Fixed(f32);
    impl Embed for Fixed {
        fn embed(&mut self, _x: &[f32]) -> Result<Vec<f32>> {
            Ok(vec![self.0, (1.0 - self.0 * self.0).max(0.0).sqrt()])
        }
    }

    const RATE: u32 = 16_000;
    const BLOCK: [f32; 512] = [0.0; 512]; // 32 ms
    const NEED: usize = 9; // 0.3 秒

    /// 区間の中で声のブロックを n 個。何ブロック目で確かになったかを返す
    fn talk(v: &mut VoiceCheck<Fixed>, n: usize, playing: bool) -> Option<usize> {
        (1..=n).find(|&i| v.update(true, i == NEED, playing, true, &BLOCK, RATE).reliable)
    }

    fn with_print(score: f32) -> VoiceCheck<Fixed> {
        let mut v = VoiceCheck::new(Fixed(score), None, NEED);
        v.print = Some(vec![1.0, 0.0]);
        v
    }

    #[test]
    fn without_a_print_or_playback_it_confirms_at_0_3_sec() {
        let mut v = VoiceCheck::new(Fixed(0.0), None, NEED);
        assert_eq!(talk(&mut v, 40, true), Some(NEED));
        v.update(false, false, false, false, &BLOCK, RATE);
        let mut v = with_print(0.0);
        assert_eq!(talk(&mut v, 40, false), Some(NEED));
    }

    #[test]
    fn the_users_voice_is_confirmed_at_0_5_sec() {
        let mut v = with_print(0.9);
        assert_eq!(talk(&mut v, 40, true), Some(16)); // 16 × 32 ms = 0.512 秒
    }

    #[test]
    fn echo_is_not_confirmed_until_the_voice_goes_on_after_playback() {
        let mut v = with_print(0.0);
        assert_eq!(talk(&mut v, 80, true), None);
        // 鳴り終わっても、すぐには割り込みにしない。さらに 0.3 秒ぶんの声が続いたら発話とみなす
        let after: Vec<bool> = (0..20).map(|_| v.update(true, false, false, true, &BLOCK, RATE).reliable).collect();
        assert_eq!(after.iter().position(|r| *r), Some(NEED - 1));
        assert_eq!(after.iter().filter(|r| **r).count(), 1);
        // 区間が閉じれば数え直し
        v.update(false, false, false, false, &BLOCK, RATE);
        assert_eq!(talk(&mut v, 20, false), Some(NEED));
    }

    #[test]
    fn playback_ending_before_the_check_still_waits_for_the_print() {
        let mut v = with_print(0.0);
        // 0.3 秒ぶんは鳴っている間に溜まり、0.5 秒の照合の前に鳴り終わった（回り込みの余韻）
        assert_eq!((1..=10).find(|&i| v.update(true, i == NEED, true, true, &BLOCK, RATE).reliable), None);
        assert_eq!((11..=40).find(|_| v.update(true, false, false, true, &BLOCK, RATE).reliable), None);
        let mut v = with_print(0.9);
        (1..=10).for_each(|i| assert!(!v.update(true, i == NEED, true, true, &BLOCK, RATE).reliable));
        assert_eq!((11..=40).find(|_| v.update(true, false, false, true, &BLOCK, RATE).reliable), Some(16));
    }
}
