//! 声紋で割り込みを確かめる（#120）。読み上げ中に声と数えたブロックの音だけを溜め、
//! 0.5 / 1.0 / 2.0 秒たまったところで声紋と比べる。どこかで超えたら本人の声、2.0 秒でも超えなければ本人ではない。
//! しきい値は spikes/speaker の計測（実際の割り込み 7 件は 1.0 秒までに全部超え、回り込みと配信の 449 窓はどれも超えなかった）。

use super::embed::{Embed, dot};

pub struct Stage {
    /// 溜めた声の秒
    pub sec: f64,
    /// これ以上なら本人
    pub min_score: f32,
}

pub const STAGES: [Stage; 3] = [Stage { sec: 0.5, min_score: 0.35 }, Stage { sec: 1.0, min_score: 0.30 }, Stage { sec: 2.0, min_score: 0.28 }];

/// 1 回の照合
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Check {
    pub sec: f64,
    pub score: f32,
    pub min_score: f32,
    pub pass: bool,
    /// 最後の段で、もう照合しない
    pub last: bool,
}

#[derive(Default)]
pub struct VoiceGate {
    audio: Vec<f32>,
    next: usize,
    passed: bool,
}

impl VoiceGate {
    /// 区間が閉じたら数え直す
    pub fn reset(&mut self) {
        self.audio.clear();
        self.next = 0;
        self.passed = false;
    }

    /// この区間で本人の声と分かった
    pub fn passed(&self) -> bool {
        self.passed
    }

    /// 声と数えたブロックを足す。段に届いたら照合して返す。
    /// 照合できない（モデルの失敗）ときは本人とみなす（割り込めなくなるより、前の動きに戻すほうがよい）
    pub fn push(&mut self, block: &[f32], rate: u32, emb: &mut dyn Embed, print: &[f32]) -> Option<Check> {
        if self.passed || self.next >= STAGES.len() {
            return None;
        }
        self.audio.extend_from_slice(block);
        let stage = &STAGES[self.next];
        if (self.audio.len() as f64) < stage.sec * f64::from(rate) {
            return None;
        }
        self.next += 1;
        let score = match emb.embed(&self.audio) {
            Ok(e) => dot(&e, print),
            Err(err) => {
                tracing::error!("声紋で確かめられない（本人の声とみなす）: {err:#}");
                f32::INFINITY
            }
        };
        let pass = score >= stage.min_score;
        self.passed = pass;
        Some(Check { sec: stage.sec, score, min_score: stage.min_score, pass, last: self.next >= STAGES.len() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Result;

    /// 声の長さに応じて決まったベクトルを返す偽物（長くなるほど本人に近づく）
    struct Fake {
        scores: Vec<f32>,
        calls: usize,
    }
    impl Embed for Fake {
        fn embed(&mut self, _x: &[f32]) -> Result<Vec<f32>> {
            let s = self.scores[self.calls];
            self.calls += 1;
            Ok(vec![s, (1.0 - s * s).max(0.0).sqrt()])
        }
    }

    const RATE: u32 = 16_000;
    const BLOCK: usize = 512; // 32 ms

    fn run(gate: &mut VoiceGate, fake: &mut Fake, blocks: usize) -> Vec<Check> {
        let print = [1.0, 0.0];
        (0..blocks).filter_map(|_| gate.push(&[0.0; BLOCK], RATE, fake, &print)).collect()
    }

    #[test]
    fn passes_at_the_first_stage_it_clears() {
        let mut g = VoiceGate::default();
        let mut f = Fake { scores: vec![0.2, 0.32], calls: 0 };
        let checks = run(&mut g, &mut f, 40);
        assert_eq!(checks.len(), 2);
        assert!(!checks[0].pass && checks[0].sec == 0.5);
        assert!(checks[1].pass && checks[1].sec == 1.0);
        assert!(g.passed());
    }

    #[test]
    fn gives_up_after_the_last_stage_and_resets() {
        let mut g = VoiceGate::default();
        let mut f = Fake { scores: vec![0.1, 0.1, 0.1, 0.9], calls: 0 };
        let checks = run(&mut g, &mut f, 200);
        assert_eq!(checks.len(), 3);
        assert!(checks.iter().all(|c| !c.pass) && checks[2].last);
        assert!(!g.passed());
        g.reset();
        let checks = run(&mut g, &mut f, 20);
        assert!(checks[0].pass);
    }
}
