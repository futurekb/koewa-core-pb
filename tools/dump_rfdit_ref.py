"""PyTorch 版 RF-DiT の参照出力を safetensors に書く（candle 版との一致テスト用）。
使い方: python -I tools/dump_rfdit_ref.py <koewa-suite のパス> <model.safetensors> <出力.safetensors>
"""
import json, sys
sys.path.insert(0, sys.argv[1])
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from irodori_tts.config import ModelConfig
from irodori_tts.model import TextToLatentRFDiT

ckpt, out = sys.argv[2], sys.argv[3]
with safe_open(ckpt, "pt") as f:
    cfg_d = json.loads(f.metadata()["config_json"])
cfg = ModelConfig(**{k: v for k, v in cfg_d.items() if k in ModelConfig.__dataclass_fields__})
model = TextToLatentRFDiT(cfg).eval()
missing, unexpected = model.load_state_dict(load_file(ckpt), strict=False)
print("missing", missing[:5], "unexpected", unexpected[:5])
torch.manual_seed(0)
B, S, T, R = 1, 40, 12, 30
ids = torch.randint(1, cfg.text_vocab_size, (B, T))
tmask = torch.ones(B, T, dtype=torch.bool); tmask[:, -2:] = False
ref = torch.randn(B, R, cfg.latent_dim * cfg.latent_patch_size)
rmask = torch.ones(B, R, dtype=torch.bool); rmask[:, -5:] = False
x_t = torch.randn(B, S, cfg.latent_dim * cfg.latent_patch_size)
t = torch.tensor([0.7])
with torch.inference_mode():
    ts, tm, ss, sm, _, _ = model.encode_conditions(ids, tmask, ref, rmask)
    kv = model.build_context_kv_cache(ts, ss)
    v = model.forward_with_encoded_conditions(x_t, t, ts, tm, ss, sm, context_kv_cache=kv)
save_file({
    "ids": ids.to(torch.int64), "text_mask": tmask.to(torch.uint8),
    "ref": ref, "ref_mask": rmask.to(torch.uint8), "x_t": x_t, "t": t,
    "text_state": ts.contiguous(), "speaker_state": ss.contiguous(), "speaker_mask": sm.to(torch.uint8),
    "v": v.contiguous(),
}, out)
print("saved", out, v.shape, float(v.abs().mean()))

# ---- サンプラー（koewa-suite の既定: independent CFG・sway・8ステップ）
from irodori_tts.rf import sample_euler_rf_cfg
x0 = torch.randn(B, S, cfg.latent_dim * cfg.latent_patch_size)
import irodori_tts.rf as rf
_orig = torch.randn
def _fixed_randn(*a, **k):
    if a and isinstance(a[0], (tuple, list, torch.Size)) and tuple(a[0]) == tuple(x0.shape):
        return x0.clone()
    return _orig(*a, **k)
rf.torch.randn = _fixed_randn
try:
    with torch.inference_mode():
        lat = sample_euler_rf_cfg(model, ids, tmask, ref, rmask, S, num_steps=8,
            cfg_scale_text=4.0, cfg_scale_speaker=4.0, cfg_guidance_mode="independent",
            cfg_min_t=0.5, cfg_max_t=1.0, t_schedule_mode="sway", sway_coeff=-1.0)
finally:
    rf.torch.randn = _orig
import safetensors.torch as st
d = st.load_file(out); d.update({"x0": x0, "latent": lat.contiguous()}); st.save_file(d, out)
print("sampler saved", float(lat.abs().mean()))
