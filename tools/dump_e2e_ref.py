"""koewa-suite の InferenceRuntime で1文を合成し、サンプラーへの入力・初期ノイズ・潜在・波形を保存する。
candle 版で同じ入力から同じ音が出るかを確かめるため。
使い方: python -I tools/dump_e2e_ref.py <koewa-suite> <model.safetensors> <dacvae.pth> <参照.wav> <文> <出力.safetensors> <出力.wav>
"""
import sys
sys.path.insert(0, sys.argv[1])
import torch
import irodori_tts.inference_runtime as ir
from safetensors.torch import save_file

suite, ckpt, codec_pth, ref_wav, text, out, out_wav = sys.argv[1:8]
cap = {}
_orig = ir.sample_euler_rf_cfg
def _hook(**kw):
    rng = torch.Generator(device="cpu").manual_seed(int(kw["seed"]))
    shape = (kw["text_input_ids"].shape[0], kw["sequence_length"], kw["model"].cfg.patched_latent_dim)
    cap["x0"] = torch.randn(shape, generator=rng)
    lat = _orig(**kw)
    cap.update(ids=kw["text_input_ids"], text_mask=kw["text_mask"], ref=kw["ref_latent"],
               ref_mask=kw["ref_mask"], latent=lat)
    return lat
ir.sample_euler_rf_cfg = _hook
rt = ir.InferenceRuntime.from_key(ir.RuntimeKey(checkpoint=ckpt, model_device="cpu", codec_repo=codec_pth))
req = ir.SamplingRequest(text=text, ref_wav=ref_wav, num_candidates=1, num_steps=8, seed=7112805793123399869 % (2**63),
    t_schedule_mode="sway", sway_coeff=-1.0, cfg_guidance_mode="independent", cfg_scale_text=4.0,
    cfg_scale_speaker=4.0, cfg_min_t=0.5, cfg_max_t=1.0, context_kv_cache=True, trim_tail=False, trim_leading=False)
rt.synthesize(req)
with torch.inference_mode():
    from irodori_tts.codec import unpatchify_latent
    cfg = rt.model.cfg
    wav = rt.codec.decode_latent(unpatchify_latent(cap["latent"], cfg.latent_patch_size, cfg.latent_dim))
save_file({"ids": cap["ids"].to(torch.int64).contiguous(), "text_mask": cap["text_mask"].to(torch.uint8).contiguous(),
    "ref": cap["ref"].float().contiguous(), "ref_mask": cap["ref_mask"].to(torch.uint8).contiguous(),
    "x0": cap["x0"].contiguous(), "latent": cap["latent"].float().contiguous(), "wav": wav.float().contiguous()}, out)
import wave, numpy as np
pcm = (wav[0, 0].clamp(-1, 1).numpy() * 32767).astype(np.int16)
with wave.open(out_wav, "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(rt.codec.sample_rate); w.writeframes(pcm.tobytes())
print("ids", tuple(cap["ids"].shape), "ref", tuple(cap["ref"].shape), "latent", tuple(cap["latent"].shape), "wav", tuple(wav.shape))
