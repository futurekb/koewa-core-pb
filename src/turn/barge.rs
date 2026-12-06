//! 割り込みの判定（koewa-suite の voice_suite/engine/barge_in.py と同じ）。
//! 区間の中で、声のある（呼び出し側が決める大きさを超えた）ブロックが min_sec ぶん溜まったら 1 回だけ true を返す。
//! 「区間が開いている」だけで数えると、閉じるまでの余韻も数えて、咳や物音でも止まる。
//! 声のあるブロックだけを足すので、音節の間の短い切れ目では途切れず、物音は足りずに終わる。区間が閉じたら数え直す。

/// ブロックの長さの下限（0 で割らないため）
const MIN_BLOCK_SEC: f64 = 1e-6;

pub struct BargeInDetector {
    /// 要るブロックの数
    pub need: usize,
    pub count: usize,
    fired: bool,
}

impl BargeInDetector {
    pub fn new(min_sec: f64, block_sec: f64) -> Self {
        Self { need: ((min_sec.max(0.0) / block_sec.max(MIN_BLOCK_SEC)).round_ties_even() as usize).max(1), count: 0, fired: false }
    }

    /// speaking: 区間が開いている。voiced: このブロックに声がある
    /// （koewa-suite は voiced を省くと true とみなす。ここでは呼び出し側が必ず渡す）
    pub fn update(&mut self, speaking: bool, voiced: bool) -> bool {
        if !speaking {
            self.count = 0;
            self.fired = false;
            return false;
        }
        if voiced {
            self.count += 1;
        }
        if self.fired || self.count < self.need {
            return false;
        }
        self.fired = true;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fires_once_after_enough_voiced_blocks() {
        let mut b = BargeInDetector::new(0.3, 0.032); // 9 ブロック
        assert_eq!(b.need, 9);
        let fired: Vec<bool> = (0..12).map(|i| b.update(true, i % 4 != 3)).collect();
        assert_eq!(fired.iter().filter(|&&f| f).count(), 1);
        assert!(fired[10]); // 声のあるブロックが 9 つ目になったところ
        assert!(!b.update(false, false));
        assert_eq!(b.count, 0);
    }
}
