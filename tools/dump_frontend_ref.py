"""koewa-suite で文ごとに、正規化した文・トークン ID・マスク・予測した長さ（log フレーム数）を書き出す。
candle 版の正規化・トークン化・長さの予測が同じ値になるかを確かめるため（examples/check_frontend.rs で比べる）。
モデルは CPU・fp32 で動かす。
使い方: python -I tools/dump_frontend_ref.py <koewa-suite> <model.safetensors> <dacvae.pth> <声.speaker.safetensors> <出力.json> <出力.safetensors>
"""
import json
import sys

sys.path.insert(0, sys.argv[1])
import torch
import irodori_tts.inference_runtime as ir
from irodori_tts.duration import build_duration_features
from irodori_tts.speaker_inversion import load_speaker_inversion_payload, speaker_inversion_batch_tensors
from irodori_tts.text_normalization import normalize_text
from safetensors.torch import save_file

SENTENCES = [
    "こんにちは。今日はいい天気ですね。",
    "「こんにちは」",
    "「『入れ子のかっこ』」",
    "「a」と「b」",
    "えっ………本当に？",
    "えー...そうなの..",
    "ちょっと～待って〜！",
    "あ―い−う",
    "ｱｲｳｴｵ　ＡＢＣ１２３",
    "Hello, world! This is a test.",
    "今日は2026年11月28日です。",
    "価格は¥1,980（税込）です。",
    "♥大好き♥",
    "●◯〇の三つ",
    "①②③の順番で",
    "《注意》ここは危ない",
    "タブ\tを含む",
    "改行[n]を含む",
    "（笑）",
    "(ため息)",
    "うーん、どうしようかな。",
    "AIとRustでTTSを作っています。",
    "東京都千代田区丸の内一丁目",
    "これは、とても、とても、長い文で、句読点がたくさんあって、どこで息継ぎをするのか分からないくらいの長さになっています。",
    "はい",
    "ん",
    "わーい！！！",
    "😀絵文字はどうなる？",
    "100%の力で!",
    "  前後に空白  ",
]

suite, ckpt, codec_pth, voice_path, out_json, out_st = sys.argv[1:7]
rt = ir.InferenceRuntime.from_key(ir.RuntimeKey(checkpoint=ckpt, model_device="cpu", codec_repo=codec_pth))
model = rt.model
hop = int(rt.codec.model.hop_length)
sr = int(rt.codec.sample_rate)
emb = load_speaker_inversion_payload(voice_path)["speaker_embedding"]
spk_state, spk_mask = speaker_inversion_batch_tensors(emb, batch_size=1, device=torch.device("cpu"), dtype=torch.float32)

rows, ids_all, mask_all, logf_all = [], [], [], []
with torch.inference_mode():
    for s in SENTENCES:
        norm = normalize_text(s).strip()
        ids, mask = rt.tokenizer.batch_encode([norm], max_length=rt.default_text_max_len)
        ts, tm, ss, sm, cs, cm = model.encode_conditions(
            text_input_ids=ids, text_mask=mask, ref_latent=None, ref_mask=None,
            speaker_state_override=spk_state, speaker_mask_override=spk_mask)
        has_spk = sm.any(dim=1)
        feats = build_duration_features([norm], token_counts=mask.sum(dim=1),
                                        max_text_len=rt.default_text_max_len, has_speaker=has_spk)
        logf = model.predict_duration_log_frames(text_state=ts, text_mask=tm, speaker_state=ss, speaker_mask=sm,
                                                 duration_features=feats, has_speaker=has_spk)
        frames = torch.expm1(logf).float().mean().item()
        min_f = max(1, -(-int(0.5 * sr) // hop))
        max_f = max(1, int(30.0 * sr // hop))
        steps = max(min_f, min(max_f, int(round(frames))))
        rows.append({"raw": s, "normalized": norm, "frames": frames, "latent_steps": steps})
        ids_all.append(ids[0]); mask_all.append(mask[0]); logf_all.append(logf.float().reshape(1))

json.dump({"sentences": rows, "max_text_len": rt.default_text_max_len, "hop": hop, "sample_rate": sr},
          open(out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
save_file({"ids": torch.stack(ids_all).to(torch.int64).contiguous(),
           "mask": torch.stack(mask_all).to(torch.uint8).contiguous(),
           "log_frames": torch.cat(logf_all).contiguous()}, out_st)
print(f"{len(rows)} sentences, max_text_len={rt.default_text_max_len}, hop={hop}")
