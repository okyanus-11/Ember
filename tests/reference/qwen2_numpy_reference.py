#!/usr/bin/env python3
"""Independent float64 NumPy reference for Ember's Qwen2 forward pass.

Development/test oracle only: this script is never used by the Ember
runtime and Ember does not depend on NumPy. It parses the GGUF file
itself (F32/F16/BF16/Q4_0/Q8_0 payloads), dequantizes in float64, and
runs the Qwen2 architecture with plain NumPy operations, so agreement
with the C++ engine is meaningful evidence for both implementations.

Usage: qwen2_numpy_reference.py MODEL.gguf token,id,... OUTPUT.npz

The output archive holds ``hidden_embed``, ``hidden_layerXX`` (the
hidden state after each decoder layer) and final ``logits``, all
float64. Compare with tests/reference/compare_logits.py.
"""

import struct
import sys

import numpy as np


class Reader:
    def __init__(self, data):
        self.data = data
        self.pos = 0

    def read(self, count):
        result = self.data[self.pos:self.pos + count]
        self.pos += count
        return result

    def unpack(self, fmt):
        value = struct.unpack_from(fmt, self.data, self.pos)[0]
        self.pos += struct.calcsize(fmt)
        return value

    def string(self):
        return self.read(self.unpack("<Q")).decode("utf-8", "replace")

    def value(self, kind):
        formats = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
                   6: "<f", 7: "<B", 10: "<Q", 11: "<q", 12: "<d"}
        if kind == 8:
            return self.string()
        if kind == 9:
            element_kind = self.unpack("<I")
            count = self.unpack("<Q")
            if element_kind == 8:
                return [self.string() for _ in range(count)]
            return [self.value(element_kind) for _ in range(count)]
        if kind == 7:
            return bool(self.unpack("<B"))
        return self.unpack(formats[kind])


def parse_gguf(path):
    with open(path, "rb") as handle:
        data = handle.read()
    reader = Reader(data)
    if reader.read(4) != b"GGUF":
        raise ValueError("invalid GGUF magic")
    if reader.unpack("<I") != 3:
        raise ValueError("only GGUF v3 is supported by the reference")
    tensor_count = reader.unpack("<Q")
    metadata_count = reader.unpack("<Q")
    metadata = {}
    for _ in range(metadata_count):
        key = reader.string()
        metadata[key] = reader.value(reader.unpack("<I"))
    alignment = int(metadata.get("general.alignment", 32))
    tensors = {}
    for _ in range(tensor_count):
        name = reader.string()
        dims = [reader.unpack("<Q") for _ in range(reader.unpack("<I"))]
        kind = reader.unpack("<I")
        offset = reader.unpack("<Q")
        tensors[name] = (dims, kind, offset)
    data_start = -(-reader.pos // alignment) * alignment
    return data, metadata, tensors, data_start


def decode_tensor(data, data_start, tensors, name):
    dims, kind, offset = tensors[name]
    pos = data_start + offset
    count = int(np.prod(dims)) if dims else 1
    if kind == 0:  # F32
        flat = np.frombuffer(data, dtype="<f4", count=count,
                              offset=pos).astype(np.float64)
    elif kind == 1:  # F16
        flat = np.frombuffer(data, dtype="<u2", count=count,
                              offset=pos).view(np.float16).astype(np.float64)
    elif kind == 30:  # BF16: high 16 bits of F32
        bits = np.frombuffer(data, dtype="<u2", count=count,
                              offset=pos).astype(np.uint32) << 16
        flat = bits.view(np.float32).astype(np.float64)
    elif kind == 2:  # Q4_0: F16 scale + 16 packed bytes per 32 values;
        # low nibble holds values 0..15, high nibble values 16..31.
        blocks = count // 32
        raw = np.frombuffer(data, dtype=np.uint8, count=blocks * 18,
                            offset=pos).reshape(blocks, 18)
        scales = raw[:, :2].copy().view("<u2").reshape(blocks) \
            .view(np.float16).astype(np.float64)
        packed = raw[:, 2:]
        low = (packed & 0x0F).astype(np.float64) - 8.0
        high = (packed >> 4).astype(np.float64) - 8.0
        flat = (np.concatenate([low, high], axis=1)
                * scales[:, None]).reshape(-1)
    elif kind == 8:  # Q8_0: F16 scale + 32 int8 per block
        blocks = count // 32
        raw = np.frombuffer(data, dtype=np.uint8, count=blocks * 34,
                            offset=pos).reshape(blocks, 34)
        scales = raw[:, :2].copy().view("<u2").reshape(blocks) \
            .view(np.float16).astype(np.float64)
        values = raw[:, 2:].view(np.int8).astype(np.float64)
        flat = (values * scales[:, None]).reshape(-1)
    else:
        raise ValueError(f"unsupported tensor type {kind} for {name}")
    # GGUF dimensions are fastest-first; reverse them into the row-major
    # [output, input] layout used by the projections below.
    shape = tuple(reversed(dims)) if len(dims) > 1 else tuple(dims)
    return flat.reshape(shape)


def rms_norm(x, weight, epsilon):
    mean_square = np.mean(x * x, axis=-1, keepdims=True)
    return x / np.sqrt(mean_square + epsilon) * weight


def silu(x):
    return x / (1.0 + np.exp(-x))


def main():
    if len(sys.argv) != 4:
        print("usage: qwen2_numpy_reference.py MODEL token,id,... OUT.npz",
              file=sys.stderr)
        return 2
    path, ids_text, out_path = sys.argv[1:4]
    token_ids = [int(value) for value in ids_text.split(",") if value]
    data, metadata, tensors, data_start = parse_gguf(path)

    hidden = int(metadata["qwen2.embedding_length"])
    layers = int(metadata["qwen2.block_count"])
    heads = int(metadata["qwen2.attention.head_count"])
    kv_heads = int(metadata["qwen2.attention.head_count_kv"])
    epsilon = float(metadata["qwen2.attention.layer_norm_rms_epsilon"])
    theta = float(metadata.get("qwen2.rope.freq_base", 1000000.0))
    head_dim = int(metadata.get("qwen2.attention.head_dim", hidden // heads))
    sequence = len(token_ids)

    def weight(name):
        return decode_tensor(data, data_start, tensors, name)

    def optional_bias(name):
        return weight(name) if name in tensors else None

    def project(x, prefix):
        result = x @ weight(prefix + ".weight").T
        bias = optional_bias(prefix + ".bias")
        return result if bias is None else result + bias

    embeddings = weight("token_embd.weight")
    state = embeddings[token_ids].copy()
    store = {"hidden_embed": state.copy()}

    half = head_dim // 2
    frequencies = theta ** (-2.0 * np.arange(half) / head_dim)
    angles = np.outer(np.arange(sequence), frequencies)
    cosines = np.cos(angles)[:, None, :]
    sines = np.sin(angles)[:, None, :]

    def rope(x):
        first, second = x[:, :, :half], x[:, :, half:]
        return np.concatenate([first * cosines - second * sines,
                               second * cosines + first * sines], axis=-1)

    group = heads // kv_heads
    scale = 1.0 / np.sqrt(head_dim)
    causal = np.triu(np.ones((sequence, sequence), dtype=bool), k=1)
    for layer in range(layers):
        prefix = f"blk.{layer}."
        residual = state
        normalized = rms_norm(state, weight(prefix + "attn_norm.weight"),
                              epsilon)
        queries = rope(project(normalized, prefix + "attn_q")
                       .reshape(sequence, heads, head_dim))
        keys = rope(project(normalized, prefix + "attn_k")
                    .reshape(sequence, kv_heads, head_dim))
        values = project(normalized, prefix + "attn_v") \
            .reshape(sequence, kv_heads, head_dim)
        attended = np.empty_like(queries)
        for head in range(heads):
            kv_head = head // group
            scores = (queries[:, head] @ keys[:, kv_head].T) * scale
            scores = np.where(causal, -np.inf, scores)
            scores -= scores.max(axis=-1, keepdims=True)
            weights = np.exp(scores)
            weights /= weights.sum(axis=-1, keepdims=True)
            attended[:, head] = weights @ values[:, kv_head]
        state = residual + project(attended.reshape(sequence, -1),
                                   prefix + "attn_output")
        residual = state
        normalized = rms_norm(state, weight(prefix + "ffn_norm.weight"),
                              epsilon)
        gate = project(normalized, prefix + "ffn_gate")
        up = project(normalized, prefix + "ffn_up")
        state = residual + project(silu(gate) * up, prefix + "ffn_down")
        store[f"hidden_layer{layer:02d}"] = state.copy()

    head_weight = weight("output.weight") \
        if "output.weight" in tensors else embeddings
    store["logits"] = rms_norm(state, weight("output_norm.weight"),
                               epsilon) @ head_weight.T
    np.savez(out_path, **store)
    print(f"reference: {layers} layers, {sequence} tokens, "
          f"last-position argmax {int(np.argmax(store['logits'][-1]))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
