"""DACVAE のデコーダ部分だけを safetensors に書き出す（weight_norm は畳み込み済み）。
公開の weights.pth から作るだけなら tools/convert_dacvae.py を使う（koewa-suite 不要）。こちらは PyTorch 版との一致確認用。
あわせて参照用のデコード結果を保存する（candle 版との一致テスト用）。
使い方: python -I tools/export_dacvae_decoder.py <koewa-suite> <weights.pth> <出力.safetensors> [<rfdit_ref.safetensors>]
"""
import json, sys
sys.path.insert(0, sys.argv[1])
import torch
from safetensors.torch import save_file, load_file
from irodori_tts.codec import DACVAECodec

codec = DACVAECodec.load(sys.argv[2], device="cpu")
m = codec.model
sd = {}
for k, v in m.quantizer.out_proj.state_dict().items():
    sd[f"out_proj.{k}"] = v
for k, v in m.decoder.model.state_dict().items():
    sd[f"model.{k}"] = v
for k, v in m.decoder.wm_model.encoder_block.pre.state_dict().items():
    if k.startswith(("0.", "1.")):  # Snake と 1ch への畳み込み（その先は使わない）
        sd[f"wm_pre.{k}"] = v
sd = {k: v.contiguous().float() for k, v in sd.items()}
meta = {"sample_rate": str(codec.sample_rate), "latent_dim": str(codec.latent_dim), "enc_latent_dim": str(m.latent_dim),
        "decoder_rates": json.dumps(list(m.decoder_rates)), "decoder_dim": str(m.decoder_dim)}
save_file(sd, sys.argv[3], metadata=meta)
print("saved", len(sd), meta)
if len(sys.argv) > 4:
    ref = load_file(sys.argv[4])
    # v3 は latent_patch_size=1（patch>1 のモデルでは unpatchify してから渡す）
    lat = ref["latent"][:, :20]
    with torch.inference_mode():
        wav = codec.decode_latent(lat)
    ref.update({"dec_latent": lat.clone().contiguous(), "wav": wav.contiguous()})
    save_file(ref, sys.argv[4])
    print("wav", tuple(wav.shape), float(wav.abs().mean()))
