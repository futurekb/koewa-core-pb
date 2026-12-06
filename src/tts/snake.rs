//! Snake 活性化 y = x + sin(αx)² / (α + 1e-9) を1回の演算で計算する（f32 だけ）。
//! candle の演算を組み合わせると mul → sin → sqr → mul → add の5回メモリを往復する。
//! DACVAE デコーダでは Snake が 29 回（4 ブロック × 7 + 最後の 1）あり、後ろのブロックは 96ch × 16 万サンプルになるので、
//! RTX 3060 でデコード全体の時間のかなりの部分を占めていた。
//! 計算の順番は元の組み合わせと同じにしてある（x·α → sin → 2乗 → ·(1/(α+1e-9)) → +x）。

use candle_core::{CpuStorage, CustomOp2, Layout, Result, Shape};

/// 1/(α + ε) の ε。codec.rs の元の実装と同じ値。
const ALPHA_EPS: f32 = 1e-9;

pub(crate) struct SnakeOp;

/// 入力の形と、連続な領域の [始め, 終わり)
struct Span {
    c: usize,
    l: usize,
    x: (usize, usize),
    alpha: (usize, usize),
}

/// x: (B, C, L)・alpha: (1, C, 1) の連続な領域を取り出す
fn dims_and_offsets(l1: &Layout, l2: &Layout) -> Result<Span> {
    let (_, c, l) = l1.shape().dims3()?;
    let (_, ca, _) = l2.shape().dims3()?;
    if ca != c || l2.shape().elem_count() != c {
        candle_core::bail!("snake: alpha {:?} は x {:?} のチャネル数と合わない", l2.shape(), l1.shape());
    }
    let (Some(o1), Some(o2)) = (l1.contiguous_offsets(), l2.contiguous_offsets()) else {
        candle_core::bail!("snake: 連続でない入力は受け付けない");
    };
    Ok(Span { c, l, x: o1, alpha: o2 })
}

impl CustomOp2 for SnakeOp {
    fn name(&self) -> &'static str {
        "snake"
    }

    fn cpu_fwd(&self, s1: &CpuStorage, l1: &Layout, s2: &CpuStorage, l2: &Layout) -> Result<(CpuStorage, Shape)> {
        let Span { c, l, x: (x0, x1), alpha: (a0, a1) } = dims_and_offsets(l1, l2)?;
        let (CpuStorage::F32(x), CpuStorage::F32(alpha)) = (s1, s2) else {
            candle_core::bail!("snake: f32 だけ対応");
        };
        let (x, alpha) = (&x[x0..x1], &alpha[a0..a1]);
        let mut out = Vec::with_capacity(x.len());
        for (row, xs) in x.chunks(l).enumerate() {
            let a = alpha[row % c];
            let inv = 1.0 / (a + ALPHA_EPS);
            out.extend(xs.iter().map(|&v| {
                let s = (v * a).sin();
                v + s * s * inv
            }));
        }
        Ok((CpuStorage::F32(out), l1.shape().clone()))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        s1: &candle_core::CudaStorage,
        l1: &Layout,
        s2: &candle_core::CudaStorage,
        l2: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        use candle_core::cuda_backend::WrapErr;
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        let Span { c, l, x: (x0, x1), alpha: (a0, a1) } = dims_and_offsets(l1, l2)?;
        let dev = &s1.device;
        let x = s1.as_cuda_slice::<f32>()?.slice(x0..x1);
        let alpha = s2.as_cuda_slice::<f32>()?.slice(a0..a1);
        let n = x1 - x0;
        let func = dev.get_or_load_custom_func(cuda::FUNC_NAME, cuda::MODULE_NAME, cuda::ptx()?)?;
        // SAFETY: すべての要素をカーネルが書く
        let out = unsafe { dev.alloc::<f32>(n)? };
        let (n32, c32, l32) = (n as u32, c as u32, l as u32);
        let mut b = func.builder();
        b.arg(&x);
        b.arg(&alpha);
        b.arg(&out);
        b.arg(&n32);
        b.arg(&c32);
        b.arg(&l32);
        // SAFETY: 引数の型と個数はカーネルの宣言と合わせてある
        unsafe { b.launch(LaunchConfig::for_num_elems(n32)) }.w()?;
        Ok((candle_core::CudaStorage::wrap_cuda_slice(out, dev.clone()), l1.shape().clone()))
    }
}

#[cfg(feature = "cuda")]
mod cuda {
    use std::sync::OnceLock;

    pub(super) const FUNC_NAME: &str = "snake_f32";
    pub(super) const MODULE_NAME: &str = "koewa_snake";
    const SRC: &str = r#"
extern "C" __global__ void snake_f32(const float* x, const float* alpha, float* y,
                                     unsigned int n, unsigned int c, unsigned int l) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a = alpha[(i / l) % c];
    float v = x[i];
    float s = sinf(v * a);
    y[i] = v + (s * s) * (1.0f / (a + 1e-9f));
}
"#;

    /// 初回に nvrtc で PTX にする（以後は使い回す）
    pub(super) fn ptx() -> candle_core::Result<&'static str> {
        static PTX: OnceLock<std::result::Result<String, String>> = OnceLock::new();
        PTX.get_or_init(|| {
            candle_core::cuda_backend::cudarc::nvrtc::compile_ptx(SRC)
                .map(|p| p.to_src())
                .map_err(|e| format!("snake: nvrtc のコンパイルに失敗: {e:?}"))
        })
        .as_deref()
        .map_err(|e| candle_core::Error::Msg(e.clone()))
    }
}
