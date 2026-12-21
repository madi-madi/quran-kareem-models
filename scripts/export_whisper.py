#!/usr/bin/env python3
"""Exports an openai-whisper checkpoint to sherpa-onnx ONNX files (fp32 and
int8) with the vendored sherpa-onnx exporter, then renames them.

Usage: export_whisper.py CHECKPOINT.pt OUT_PREFIX
Writes OUT_PREFIX-encoder.int8.onnx, OUT_PREFIX-decoder.int8.onnx,
OUT_PREFIX-tokens.txt (and the fp32 files) in the current directory.
"""

import importlib.util
import os
import sys
from pathlib import Path

import whisper

HERE = Path(__file__).resolve().parent


def main() -> None:
    ckpt, prefix = sys.argv[1], sys.argv[2]
    spec = importlib.util.spec_from_file_location(
        "sherpa_export", HERE / "third_party" / "sherpa_onnx_export_onnx.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    # The exporter loads models by name; ours is a local checkpoint with the
    # dimensions of whisper "tiny" (80 mel bins), so it is exported as "tiny".
    mod.load_model = lambda name: whisper.load_model(ckpt)
    sys.argv = ["export-onnx.py", "--model", "tiny"]
    mod.main()
    for suffix in [
        "encoder.onnx",
        "decoder.onnx",
        "encoder.int8.onnx",
        "decoder.int8.onnx",
        "tokens.txt",
    ]:
        os.replace(f"tiny-{suffix}", f"{prefix}-{suffix}")
        print(f"{prefix}-{suffix}", os.path.getsize(f"{prefix}-{suffix}"))


if __name__ == "__main__":
    main()
