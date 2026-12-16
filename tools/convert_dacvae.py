"""DACVAE の weights.pth を、koewa-core が読む safetensors（デコーダ／エンコーダ）に変換する。

重みは Aratako/Semantic-DACVAE-Japanese-32dim の weights.pth（公開）。
koewa-suite や Irodori-TTS 本体のコードは要らない。torch・safetensors・numpy だけを使う。

使い方:
    python tools/convert_dacvae.py <weights.pth> <出力フォルダ>

出力フォルダに dacvae_decoder.safetensors と dacvae_encoder.safetensors を書く。
weight_norm（weight_g / weight_v、または parametrizations 形式）は畳み込んで
ふつうの weight にする。既にある出力は上書きする（変換し直しを想定）。

weights.pth の中身は audiotools の BaseModel.save 形式
({"state_dict": ..., "metadata": {"kwargs": {...}}}) を想定し、
torch.load(weights_only=True) で読む（任意コードは実行しない）。
"""

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

# デコーダ側に要る接頭辞（元キー → 出力キー）。wm は透かしの枝のうち
# forward_no_conv で通る pre.0（Snake）と pre.1（1ch への畳み込み）だけ。
DECODER_PREFIXES = (
    ("quantizer.out_proj.", "out_proj."),
    ("decoder.model.", "model."),
    ("decoder.wm_model.encoder_block.pre.0.", "wm_pre.0."),
    ("decoder.wm_model.encoder_block.pre.1.", "wm_pre.1."),
)
ENCODER_PREFIXES = (
    ("encoder.block.", "block."),
    ("quantizer.in_proj.", "in_proj."),
)


def fold_weight_norm(sd: dict) -> dict:
    """weight_g / weight_v（と parametrizations 形式）を weight に畳み込む。"""
    out = {}
    folded = set()
    for key, value in sd.items():
        if key.endswith(".weight_g"):
            base = key[: -len(".weight_g")]
            g, v = value, sd[base + ".weight_v"]
        elif key.endswith(".parametrizations.weight.original0"):
            base = key[: -len(".parametrizations.weight.original0")]
            g, v = value, sd[base + ".parametrizations.weight.original1"]
        else:
            continue
        # weight_norm は dim=0（出力チャネルごと）に g * v / ||v||
        norm = v.flatten(1).norm(dim=1).reshape(-1, *([1] * (v.dim() - 1)))
        out[base + ".weight"] = g * v / norm
        folded.add(base)
    for key, value in sd.items():
        if key.endswith((".weight_g", ".weight_v")):
            continue
        if ".parametrizations.weight.original" in key:
            continue
        out[key] = value
    if not folded:
        print("警告: weight_norm のキーが無かった（すでに畳み込み済みか、形式が違う）")
    return out


def pick(sd: dict, prefixes) -> dict:
    out = {}
    for src, dst in prefixes:
        hits = {dst + k[len(src):]: v for k, v in sd.items() if k.startswith(src)}
        if not hits:
            raise SystemExit(f"weights.pth に {src}* が無い（DACVAE の重みか確かめる）")
        out.update(hits)
    return {k: v.contiguous().float() for k, v in sorted(out.items())}


def shape_of(sd: dict, key: str) -> tuple:
    if key not in sd:
        raise SystemExit(f"weights.pth に {key} が無い（DACVAE の重みか確かめる）")
    return tuple(sd[key].shape)


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    weights_path, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
        raise SystemExit("weights.pth の形式が想定と違う（state_dict が無い）")
    kwargs = checkpoint.get("metadata", {}).get("kwargs", {})
    sd = fold_weight_norm(checkpoint["state_dict"])

    # 次元は重みの形から読む（kwargs の表記ゆれに左右されないため）。
    # in_proj: (2*latent_dim, enc_latent_dim, 1)、out_proj: (enc_latent_dim, latent_dim, 1)
    in_shape = shape_of(sd, "quantizer.in_proj.weight")
    out_shape = shape_of(sd, "quantizer.out_proj.weight")
    latent_dim, enc_latent_dim = in_shape[0] // 2, in_shape[1]
    if out_shape != (enc_latent_dim, latent_dim, 1):
        raise SystemExit(f"in_proj {in_shape} と out_proj {out_shape} の形が合わない")
    decoder_dim = shape_of(sd, "decoder.model.0.weight")[0]
    encoder_dim = shape_of(sd, "encoder.block.0.weight")[0]
    sample_rate = int(kwargs.get("sample_rate", 48000))

    # レート（アップ／ダウンサンプルの倍率）は kwargs を正とし、無ければ
    # 転置畳み込み／ダウン畳み込みのカーネル幅（= 2*stride）から読む。
    decoder_rates = kwargs.get("decoder_rates")
    if not decoder_rates:
        decoder_rates = []
        i = 1
        while f"decoder.model.{i}.block.1.weight" in sd:
            decoder_rates.append(shape_of(sd, f"decoder.model.{i}.block.1.weight")[2] // 2)
            i += 1
    encoder_rates = kwargs.get("encoder_rates")
    if not encoder_rates:
        encoder_rates = []
        i = 1
        while f"encoder.block.{i}.block.4.weight" in sd:
            encoder_rates.append(shape_of(sd, f"encoder.block.{i}.block.4.weight")[2] // 2)
            i += 1
    if not decoder_rates or not encoder_rates:
        raise SystemExit("decoder_rates / encoder_rates を決められない")

    out_dir.mkdir(parents=True, exist_ok=True)
    decoder = pick(sd, DECODER_PREFIXES)
    decoder_meta = {
        "sample_rate": str(sample_rate),
        "latent_dim": str(latent_dim),
        "enc_latent_dim": str(enc_latent_dim),
        "decoder_rates": json.dumps([int(r) for r in decoder_rates]),
        "decoder_dim": str(decoder_dim),
    }
    save_file(decoder, str(out_dir / "dacvae_decoder.safetensors"), metadata=decoder_meta)
    print(f"dacvae_decoder.safetensors: {len(decoder)} tensors {decoder_meta}")

    encoder = pick(sd, ENCODER_PREFIXES)
    encoder_meta = {
        "sample_rate": str(sample_rate),
        "latent_dim": str(latent_dim),
        "enc_latent_dim": str(enc_latent_dim),
        "encoder_rates": json.dumps([int(r) for r in encoder_rates]),
        "encoder_dim": str(encoder_dim),
    }
    save_file(encoder, str(out_dir / "dacvae_encoder.safetensors"), metadata=encoder_meta)
    print(f"dacvae_encoder.safetensors: {len(encoder)} tensors {encoder_meta}")


if __name__ == "__main__":
    main()
