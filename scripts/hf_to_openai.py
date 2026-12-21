#!/usr/bin/env python3
"""Converts a Hugging Face (transformers) Whisper checkpoint to the
openai-whisper checkpoint format, so the sherpa-onnx exporter can load it.

The conversion only renames weights; it is checked by loading with
strict=True and by comparing the logits of both models on the same input.
"""

import argparse

import torch
import whisper
from transformers import WhisperForConditionalGeneration
from whisper.model import ModelDimensions, Whisper

# Order matters: longer, more specific names first.
RENAMES = [
    ("encoder.embed_positions.weight", "encoder.positional_embedding"),
    ("decoder.embed_positions.weight", "decoder.positional_embedding"),
    ("decoder.embed_tokens", "decoder.token_embedding"),
    ("encoder.layer_norm.", "encoder.ln_post."),
    ("decoder.layer_norm.", "decoder.ln."),
    (".layers.", ".blocks."),
    ("self_attn_layer_norm", "attn_ln"),
    ("encoder_attn_layer_norm", "cross_attn_ln"),
    ("final_layer_norm", "mlp_ln"),
    ("self_attn.q_proj", "attn.query"),
    ("self_attn.k_proj", "attn.key"),
    ("self_attn.v_proj", "attn.value"),
    ("self_attn.out_proj", "attn.out"),
    ("encoder_attn.q_proj", "cross_attn.query"),
    ("encoder_attn.k_proj", "cross_attn.key"),
    ("encoder_attn.v_proj", "cross_attn.value"),
    ("encoder_attn.out_proj", "cross_attn.out"),
    (".fc1.", ".mlp.0."),
    (".fc2.", ".mlp.2."),
]


def rename(key: str) -> str:
    for old, new in RENAMES:
        key = key.replace(old, new)
    return key


@torch.no_grad()
def convert(hf_dir: str, out: str) -> None:
    hf = WhisperForConditionalGeneration.from_pretrained(hf_dir).eval()
    c = hf.config
    dims = {
        "n_mels": c.num_mel_bins,
        "n_vocab": c.vocab_size,
        "n_audio_ctx": c.max_source_positions,
        "n_audio_state": c.d_model,
        "n_audio_head": c.encoder_attention_heads,
        "n_audio_layer": c.encoder_layers,
        "n_text_ctx": c.max_target_positions,
        "n_text_state": c.d_model,
        "n_text_head": c.decoder_attention_heads,
        "n_text_layer": c.decoder_layers,
    }
    state = {rename(k): v for k, v in hf.model.state_dict().items()}
    model = Whisper(ModelDimensions(**dims)).eval()
    model.load_state_dict(state, strict=True)  # every weight, no extras

    # Same logits from both models.
    mel = torch.randn(1, c.num_mel_bins, 3000)
    tokens = torch.tensor([[50258, 50272, 50359, 50363, 1000, 2000]])
    hf_logits = hf(input_features=mel, decoder_input_ids=tokens).logits
    oa_logits = model(mel, tokens)
    diff = (hf_logits - oa_logits).abs().max().item()
    print(f"dims {dims}\nmax logit difference {diff:.2e}")
    if diff > 1e-3:
        raise SystemExit(f"conversion mismatch: {diff}")

    torch.save({"dims": dims, "model_state_dict": model.state_dict()}, out)
    whisper.load_model(out)  # loads with openai-whisper itself
    print(f"wrote {out}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("hf_dir")
    p.add_argument("out")
    a = p.parse_args()
    convert(a.hf_dir, a.out)


if __name__ == "__main__":
    main()
