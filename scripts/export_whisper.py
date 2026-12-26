#!/usr/bin/env python3
"""Exports an openai-whisper checkpoint to sherpa-onnx ONNX files (fp32 and
int8) with the vendored sherpa-onnx exporter, then renames them.

Usage: export_whisper.py CHECKPOINT.pt OUT_PREFIX SIZE   (SIZE: tiny or base)
Writes OUT_PREFIX-encoder.int8.onnx, OUT_PREFIX-decoder.int8.onnx,
OUT_PREFIX-tokens.txt (and the fp32 files) in the current directory.
"""

import importlib.util
import os
import sys
from pathlib import Path

import torch
import whisper
from onnxruntime.quantization import QuantType, quantize_dynamic
from whisper.model import disable_sdpa

HERE = Path(__file__).resolve().parent


def main() -> None:
    ckpt, prefix, size = sys.argv[1:4]
    spec = importlib.util.spec_from_file_location(
        "sherpa_export", HERE / "third_party" / "sherpa_onnx_export_onnx.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    # The exporter loads models by name; ours is a local checkpoint with the
    # dimensions of whisper SIZE, so it is exported under that name.
    mod.load_model = lambda name: whisper.load_model(ckpt)
    sys.argv = ["export-onnx.py", "--model", size]
    # Same as the exporter's own __main__ block: tracing fails with SDPA on.
    # See https://github.com/k2-fsa/sherpa-onnx/issues/1764
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with disable_sdpa():
        mod.main()
    # The exporter leaves the decoder's token embedding in fp32, most of the
    # file. Quantizing it too (Gather) makes the download much smaller.
    if size != "tiny":
        quantize_dynamic(
            model_input=f"{size}-decoder.onnx",
            model_output=f"{size}-decoder.int8.onnx",
            op_types_to_quantize=["MatMul", "Gather"],
            weight_type=QuantType.QInt8,
        )
    for suffix in [
        "encoder.onnx",
        "decoder.onnx",
        "encoder.int8.onnx",
        "decoder.int8.onnx",
        "tokens.txt",
    ]:
        os.replace(f"{size}-{suffix}", f"{prefix}-{suffix}")
        print(f"{prefix}-{suffix}", os.path.getsize(f"{prefix}-{suffix}"))


if __name__ == "__main__":
    main()
