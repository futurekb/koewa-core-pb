//! DACVAE デコーダの「行列積・畳み込みのあとの要素ごとの処理」を1回の CUDA カーネルにまとめる（f32・CUDA だけ）。
//! デコーダの後ろのブロックはテンソル 1 枚が 250 MB ほどあり、candle の演算を重ねるとそのたびに全体を往復する。
//!
//! - `BiasResidual`: y = a + bias[c] + r（幅 1 の畳み込みの後のバイアスと残差）。
//! - `Interleave`: 転置畳み込みを「幅 2 の畳み込み（出力 s×Cout チャネル）」で計算したあとの並べ替え・切り落とし・バイアス。
//!
//! 足す順番は組み合わせ版と同じにしてあり、結果は同じになる。

// CUDA なしのビルドでは cuda_fwd が無く、設定値や補助関数を使わない
#![cfg_attr(not(feature = "cuda"), allow(dead_code))]

use candle_core::{CpuStorage, CustomOp2, CustomOp3, Layout, Result, Shape};

fn contiguous(l: &Layout, what: &str) -> Result<(usize, usize)> {
    l.contiguous_offsets()
        .ok_or_else(|| candle_core::Error::Msg(format!("{what}: 連続でない入力は受け付けない")))
}

/// a・r: (B, C, L)、bias: (C) の f32。y = (a + bias) + r。
pub(crate) struct BiasResidual;

impl CustomOp3 for BiasResidual {
    fn name(&self) -> &'static str {
        "bias-residual"
    }
    fn cpu_fwd(
        &self,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
        _: &CpuStorage,
        _: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("bias-residual: CUDA だけ")
    }
    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        s1: &candle_core::CudaStorage,
        l1: &Layout,
        s2: &candle_core::CudaStorage,
        l2: &Layout,
        s3: &candle_core::CudaStorage,
        l3: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        let (_, c, l) = l1.shape().dims3()?;
        if l2.shape().dims() != [c] || l3.shape() != l1.shape() {
            candle_core::bail!("bias-residual: 形が合わない {:?} {:?} {:?}", l1.shape(), l2.shape(), l3.shape());
        }
        let offs = [contiguous(l1, "bias-residual")?, contiguous(l2, "bias-residual")?, contiguous(l3, "bias-residual")?];
        let n = (offs[0].1 - offs[0].0) as u32;
        let out = cuda::launch("bias_residual", [s1, s2, s3], offs, n, &[n, c as u32, l as u32])?;
        Ok((out, l1.shape().clone()))
    }
}

/// y: (B, s×Cout, Q) の幅 2 の畳み込みの出力（チャネル r×Cout + co が位相 r）、bias: (Cout)。
/// 出力 (B, Cout, len) の位置 n には y[r×Cout + co, q] + bias[co]（m = n + padding、q = m / s、r = m % s）を書く。
pub(crate) struct Interleave {
    pub stride: usize,
    pub padding: usize,
    pub len: usize,
}

impl CustomOp2 for Interleave {
    fn name(&self) -> &'static str {
        "convtr-interleave"
    }
    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("convtr-interleave: CUDA だけ")
    }
    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        s1: &candle_core::CudaStorage,
        l1: &Layout,
        s2: &candle_core::CudaStorage,
        l2: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        let (b, sc, q) = l1.shape().dims3()?;
        let s = self.stride;
        let cout = l2.shape().elem_count();
        if sc != s * cout || self.padding + self.len > q * s {
            candle_core::bail!("convtr-interleave: 形が合わない {:?} bias {:?} s={s} len={}", l1.shape(), l2.shape(), self.len);
        }
        let offs = [contiguous(l1, "convtr-interleave")?, contiguous(l2, "convtr-interleave")?];
        let n = (b * cout * self.len) as u32;
        let ints = [n, cout as u32, self.len as u32, q as u32, s as u32, self.padding as u32];
        let out = cuda::launch("interleave", [s1, s2], offs, n, &ints)?;
        Ok((out, Shape::from((b, cout, self.len))))
    }
}

#[cfg(feature = "cuda")]
mod cuda {
    use candle_core::cuda_backend::WrapErr;
    use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
    use candle_core::{CudaStorage, Result};
    use std::sync::OnceLock;

    const MODULE_NAME: &str = "koewa_codec_ops";
    const SRC: &str = r#"
extern "C" __global__ void bias_residual(const float* a, const float* bias, const float* r, float* y,
                                         unsigned int n, unsigned int c, unsigned int l) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    y[i] = (a[i] + bias[(i / l) % c]) + r[i];
}
extern "C" __global__ void interleave(const float* x, const float* bias, float* y,
                                      unsigned int n, unsigned int cout, unsigned int len,
                                      unsigned int q, unsigned int s, unsigned int pad) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned int pos = i % len;
    unsigned int co = (i / len) % cout;
    unsigned int b = i / (len * cout);
    unsigned int m = pos + pad;
    unsigned int ph = m % s, t = m / s;
    y[i] = x[((unsigned long long)b * s * cout + (unsigned long long)ph * cout + co) * q + t] + bias[co];
}
"#;

    /// 初回に nvrtc で PTX にする（以後は使い回す）
    fn ptx() -> Result<&'static str> {
        static PTX: OnceLock<std::result::Result<String, String>> = OnceLock::new();
        PTX.get_or_init(|| {
            candle_core::cuda_backend::cudarc::nvrtc::compile_ptx(SRC)
                .map(|p| p.to_src())
                .map_err(|e| format!("codec_ops: nvrtc のコンパイルに失敗: {e:?}"))
        })
        .as_deref()
        .map_err(|e| candle_core::Error::Msg(e.clone()))
    }

    /// 入力（すべて f32）を順に渡し、要素数 n の出力を作って `name` を起動する。
    pub(super) fn launch<const N: usize>(
        name: &str,
        inputs: [&CudaStorage; N],
        offs: [(usize, usize); N],
        n: u32,
        ints: &[u32],
    ) -> Result<CudaStorage> {
        let dev = &inputs[0].device;
        let slices = inputs
            .iter()
            .zip(offs)
            .map(|(s, (a, b))| Ok(s.as_cuda_slice::<f32>()?.slice(a..b)))
            .collect::<Result<Vec<_>>>()?;
        let func = dev.get_or_load_custom_func(name, MODULE_NAME, ptx()?)?;
        // SAFETY: すべての要素をカーネルが書く
        let out = unsafe { dev.alloc::<f32>(n as usize)? };
        let mut b = func.builder();
        for s in &slices {
            b.arg(s);
        }
        b.arg(&out);
        for v in ints {
            b.arg(v);
        }
        // SAFETY: 引数の型と個数はカーネルの宣言と合わせてある
        unsafe { b.launch(LaunchConfig::for_num_elems(n)) }.w()?;
        Ok(CudaStorage::wrap_cuda_slice(out, dev.clone()))
    }
}
