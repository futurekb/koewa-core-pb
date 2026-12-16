"""DACVAE のエンコーダ部分だけを safetensors に書き出す（weight_norm は畳み込み済み）。
公開の weights.pth から作るだけなら tools/convert_dacvae.py を使う（koewa-suite 不要）。こちらは PyTorch 版との一致確認用。
あわせて、参照音声を PyTorch 版で処理した結果（前処理した波形・潜在・話者の状態）を書く（candle 版との一致の確認用）。
使い方: python -I tools/export_dacvae_encoder.py <koewa-suite> <weights.pth> <出力.safetensors> [<参照.wav> <model.safetensors> <参照の出力.safetensors>]
"""
import json
import sys

sys.path.insert(0, sys.argv[1])
import torch
import torchaudio
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from irodori_tts.audio_io import load_audio_file
from irodori_tts.codec import DACVAECodec

# koewa-suite の参照音声の既定
MAX_REF_SECONDS = 30.0
NORMALIZE_DB = -16.0

codec = DACVAECodec.load(sys.argv[2], device="cpu")
m = codec.model
sd = {f"block.{k}": v for k, v in m.encoder.block.state_dict().items()}
sd.update({f"in_proj.{k}": v for k, v in m.quantizer.in_proj.state_dict().items()})
sd = {k: v.contiguous().float() for k, v in sd.items()}
meta = {"sample_rate": str(codec.sample_rate), "latent_dim": str(codec.latent_dim), "enc_latent_dim": str(m.latent_dim),
        "encoder_rates": json.dumps(list(m.encoder_rates)), "encoder_dim": str(m.encoder_dim)}
save_file(sd, sys.argv[3], metadata=meta)
print("saved", len(sd), meta)

if len(sys.argv) > 6:
    from irodori_tts.config import ModelConfig
    from irodori_tts.model import TextToLatentRFDiT

    wav, sr = load_audio_file(sys.argv[4])
    wav = wav[:, : int(MAX_REF_SECONDS * sr)].mean(dim=0, keepdim=True)
    with torch.inference_mode():
        resampled = torchaudio.functional.resample(wav, sr, codec.sample_rate) if sr != codec.sample_rate else wav
        prepared = codec._normalize_loudness(resampled[0], sample_rate=codec.sample_rate, target_db=NORMALIZE_DB)
        latent = codec.encode_waveform(wav.unsqueeze(0), sr, normalize_db=NORMALIZE_DB, ensure_max=True)
        with safe_open(sys.argv[5], "pt") as f:
            cfg_d = json.loads(f.metadata()["config_json"])
        cfg = ModelConfig(**{k: v for k, v in cfg_d.items() if k in ModelConfig.__dataclass_fields__})
        model = TextToLatentRFDiT(cfg).eval()
        model.load_state_dict(load_file(sys.argv[5]), strict=False)
        mask = torch.ones(1, latent.shape[1], dtype=torch.bool)
        state = model.speaker_norm(model.speaker_encoder(latent, mask))
        state, _ = model._prepend_masked_mean_token(state, mask)
    save_file({"wav": prepared.contiguous(), "latent": latent.contiguous(), "speaker_state": state.contiguous()}, sys.argv[6])
    print("ref", tuple(prepared.shape), tuple(latent.shape), tuple(state.shape))
