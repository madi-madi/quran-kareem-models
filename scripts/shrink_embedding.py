#!/usr/bin/env python3
"""Drops the fp32 copy of the token embedding from an int8 Whisper decoder.

The quantizer stores the embedding as int8 for the lookup, but keeps the
fp32 weight for the output projection that shares it: more than half of the
file. Here that fp32 weight is computed from the int8 one instead, with
plain Cast/Sub/Mul nodes that onnxruntime folds into a constant when it
loads the model, so decoding is as fast as before.

Usage: shrink_embedding.py DECODER.int8.onnx   (rewritten in place)
"""

import os
import sys

import onnx
from onnx import TensorProto, helper

WEIGHT = "textDecoder.token_embedding.weight"


def shrink(path: str) -> None:
    before = os.path.getsize(path)
    model = onnx.load(path)
    graph = model.graph
    init = {i.name: i for i in graph.initializer}
    for name in (WEIGHT, f"{WEIGHT}_quantized", f"{WEIGHT}_scale", f"{WEIGHT}_zero_point"):
        if name not in init:
            raise SystemExit(f"missing {name}: the exporter changed")
    graph.initializer.remove(init[WEIGHT])
    nodes = [
        helper.make_node("Cast", [f"{WEIGHT}_quantized"], ["emb_q"], to=TensorProto.FLOAT),
        helper.make_node("Cast", [f"{WEIGHT}_zero_point"], ["emb_zp"], to=TensorProto.FLOAT),
        helper.make_node("Sub", ["emb_q", "emb_zp"], ["emb_c"]),
        helper.make_node("Mul", ["emb_c", f"{WEIGHT}_scale"], [WEIGHT]),
    ]
    for i, node in enumerate(nodes):
        graph.node.insert(i, node)
    onnx.checker.check_model(model)
    onnx.save(model, path)
    print(f"{path}: {before} -> {os.path.getsize(path)} bytes")


if __name__ == "__main__":
    shrink(sys.argv[1])
