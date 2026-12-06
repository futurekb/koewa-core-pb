//! サンプルレートの変換（モノラル f32）。rubato の FFT 方式（FftFixedIn）を使う。
//! koewa-suite は scipy.signal.resample_poly。どちらも帯域外を落とすフィルタつきで、線形補間より音が劣化しにくい。
//! 流しながら少しずつ変換する StreamResampler と、波形をまとめて変換する resample を持つ。

use anyhow::Result;
use rubato::{FftFixedIn, Resampler};

/// 1 回に変換する入力のフレーム数
const CHUNK_IN: usize = 1024;
/// FFT を分ける数（小さい FFT にして遅延を抑える）
const SUB_CHUNKS: usize = 2;

/// 少しずつ入れて少しずつ取り出す変換器。出力の先頭の遅延（フィルタのぶん）は捨てるので、
/// 入力の i 番目と出力の i × out/in 番目が同じ時刻になる。
pub struct StreamResampler {
    /// 同じレートなら None（そのまま通す）
    inner: Option<FftFixedIn<f32>>,
    pending: Vec<f32>,
    /// まだ捨てていない先頭の遅延
    delay_left: usize,
    in_rate: u32,
    out_rate: u32,
    consumed: u64,
    produced: u64,
}

impl StreamResampler {
    pub fn new(in_rate: u32, out_rate: u32) -> Result<Self> {
        let inner = if in_rate == out_rate {
            None
        } else {
            Some(FftFixedIn::<f32>::new(in_rate as usize, out_rate as usize, CHUNK_IN, SUB_CHUNKS, 1)?)
        };
        let delay_left = inner.as_ref().map_or(0, |r| r.output_delay());
        Ok(Self { inner, pending: Vec::new(), delay_left, in_rate, out_rate, consumed: 0, produced: 0 })
    }

    pub fn in_rate(&self) -> u32 {
        self.in_rate
    }
    pub fn out_rate(&self) -> u32 {
        self.out_rate
    }

    /// input を足し、変換できた分を out の後ろに足す
    pub fn push(&mut self, input: &[f32], out: &mut Vec<f32>) -> Result<()> {
        self.consumed += input.len() as u64;
        let Some(r) = self.inner.as_mut() else {
            out.extend_from_slice(input);
            self.produced += input.len() as u64;
            return Ok(());
        };
        self.pending.extend_from_slice(input);
        let mut start = 0;
        while self.pending.len() - start >= r.input_frames_next() {
            let n = r.input_frames_next();
            let y = r.process(&[&self.pending[start..start + n]], None)?;
            start += n;
            Self::append(&mut self.delay_left, &mut self.produced, &y[0], out);
        }
        self.pending.drain(..start);
        Ok(())
    }

    /// 残りを出し切る。出力の長さは、入力の長さ × out/in（四捨五入）にそろえる。
    /// 一度きり: flush のあとに push すると時刻がずれるので、続けるなら作り直す。
    pub fn flush(&mut self, out: &mut Vec<f32>) -> Result<()> {
        let want = (self.consumed as f64 * self.out_rate as f64 / self.in_rate as f64).round() as u64;
        if let Some(r) = self.inner.as_mut() {
            let rest = std::mem::take(&mut self.pending);
            // 残りが 0 のとき Some(&[]) を渡すと rubato はエラーを返すので、そのときは渡さない
            if !rest.is_empty() {
                let y = r.process_partial(Some(&[&rest[..]]), None)?;
                Self::append(&mut self.delay_left, &mut self.produced, &y[0], out);
            }
            // フィルタの遅延ぶんが残っているので、0 を入れて押し出す
            while self.produced < want {
                let y = r.process_partial::<&[f32]>(None, None)?;
                if y[0].is_empty() {
                    break;
                }
                Self::append(&mut self.delay_left, &mut self.produced, &y[0], out);
            }
        }
        if self.produced > want {
            out.truncate(out.len() - (self.produced - want) as usize);
            self.produced = want;
        }
        Ok(())
    }

    fn append(delay_left: &mut usize, produced: &mut u64, y: &[f32], out: &mut Vec<f32>) {
        let skip = (*delay_left).min(y.len());
        *delay_left -= skip;
        out.extend_from_slice(&y[skip..]);
        *produced += (y.len() - skip) as u64;
    }
}

/// 波形をまとめて変換する（長さは入力 × out/in の四捨五入）
pub fn resample(input: &[f32], in_rate: u32, out_rate: u32) -> Result<Vec<f32>> {
    if in_rate == out_rate {
        return Ok(input.to_vec());
    }
    let mut r = StreamResampler::new(in_rate, out_rate)?;
    let mut out = Vec::with_capacity(input.len() * out_rate as usize / in_rate as usize + CHUNK_IN);
    r.push(input, &mut out)?;
    r.flush(&mut out)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(freq: f32, rate: u32, n: usize) -> Vec<f32> {
        (0..n).map(|i| (2.0 * std::f32::consts::PI * freq * i as f32 / rate as f32).sin() * 0.5).collect()
    }

    /// 両端（フィルタの立ち上がり）を除いた最大誤差
    fn max_err(a: &[f32], b: &[f32], edge: usize) -> f32 {
        a.iter().zip(b).skip(edge).take(a.len().min(b.len()) - 2 * edge).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
    }

    #[test]
    fn resamples_sine_without_shift() -> Result<()> {
        for (from, to) in [(48_000u32, 16_000u32), (16_000, 48_000), (44_100, 48_000), (48_000, 44_100)] {
            let n = from as usize; // 1 秒
            let y = resample(&sine(440.0, from, n), from, to)?;
            let want = sine(440.0, to, to as usize);
            assert_eq!(y.len(), to as usize, "{from} → {to}");
            let err = max_err(&y, &want, to as usize / 20);
            // 下げるときはフィルタの遅延が出力のサンプルで割り切れず、半サンプル以内ずれる（16 kHz で 31 µs 以内）。
            // 440 Hz・振幅 0.5 で半サンプルずれると誤差は約 0.04。上げるときはずれない。
            let tol = if to < from { 0.045 } else { 5e-3 };
            assert!(err < tol, "{from} → {to}: err {err}");
        }
        Ok(())
    }

    #[test]
    fn stream_matches_whole() -> Result<()> {
        let x = sine(300.0, 48_000, 30_000);
        let whole = resample(&x, 48_000, 16_000)?;
        let mut r = StreamResampler::new(48_000, 16_000)?;
        let mut out = Vec::new();
        for c in x.chunks(777) {
            r.push(c, &mut out)?;
        }
        r.flush(&mut out)?;
        assert_eq!(out.len(), whole.len());
        assert!(max_err(&out, &whole, 0) < 1e-6);
        Ok(())
    }

    /// 長さが 0 や CHUNK_IN の倍数でも出し切れる（残りが 0 のときの扱い）
    #[test]
    fn flush_handles_chunk_boundaries() -> Result<()> {
        for n in [0usize, 1, CHUNK_IN, 2 * CHUNK_IN, 2 * CHUNK_IN + 1] {
            for (from, to) in [(48_000u32, 16_000u32), (16_000, 48_000), (44_100, 48_000)] {
                let y = resample(&sine(300.0, from, n), from, to)?;
                let want = (n as f64 * to as f64 / from as f64).round() as usize;
                assert_eq!(y.len(), want, "n={n} {from} → {to}");
            }
        }
        Ok(())
    }

    #[test]
    fn same_rate_passes_through() -> Result<()> {
        let x = sine(100.0, 16_000, 500);
        assert_eq!(resample(&x, 16_000, 16_000)?, x);
        Ok(())
    }
}
