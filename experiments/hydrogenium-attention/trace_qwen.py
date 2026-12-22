"""Optional read-only CPU probe of the first cycle of the local Qwen3.5-9B-Base."""
import argparse
import gc
import hashlib
import inspect
import json
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from tokenizers import Tokenizer
from transformers.models.qwen3_5 import modeling_qwen3_5 as hf

def load(model, index, name, indices=None):
    key = "model.language_model." + name
    with safe_open(model / index[key], framework="pt", device="cpu") as f:
        value = f.get_tensor(key)
        if indices is not None:
            value = value[indices]
        return value.float()


@torch.inference_mode()
def trace(kind, n, folder, model, sources):
    start = time.monotonic()
    text = "\n\n".join(path.read_text(encoding="utf-8") for path in sources)
    ids = Tokenizer.from_file(str(model / "tokenizer.json")).encode(text, add_special_tokens=False).ids[:n]
    if len(ids) != n:
        raise ValueError(f"{kind}: {len(ids)} tokens available, {n} requested")
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    cfg = hf.Qwen3_5TextConfig(**json.loads((model / "config.json").read_text())["text_config"])
    cfg._attn_implementation = "eager"
    x = load(model, index, "embed_tokens.weight", torch.tensor(ids))[None]
    rope = hf.Qwen3_5TextRotaryEmbedding(cfg)(x, torch.arange(n)[None])
    out = dict(ids_sha256=hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest())
    # Keep a short input to the original recurrence to check function-preserving transfer.
    original = hf.torch_chunk_gated_delta_rule
    cpu_forward = inspect.unwrap(original)

    def observe(*args, **kwargs):
        y = cpu_forward(*args, **kwargs)
        for key, tensor in zip(("rq", "rk", "rv", "rg", "rb"), args[:5]):
            out[key] = tensor[0, :64].clone().numpy()
        for key, alias in [("g", "rg"), ("beta", "rb")]:
            if key in kwargs:
                out[alias] = kwargs[key][0, :64].clone().numpy()
        out["rout"] = y[0][0, :64].clone().numpy()
        return y

    for i in range(4):
        with torch.device("meta"):
            layer = hf.Qwen3_5DecoderLayer(cfg, i)
        if i == 3:
            del layer.mlp, layer.post_attention_layernorm
        layer.load_state_dict({k: load(model, index, f"layers.{i}.{k}") for k in layer.state_dict()},
                              strict=True, assign=True)
        layer.eval()
        if i < 3:
            try:
                hf.torch_chunk_gated_delta_rule = observe if i == 0 else cpu_forward
                x = layer(x, position_embeddings=rope)
            finally:
                hf.torch_chunk_gated_delta_rule = original
        else:
            attn = layer.self_attn
            x = layer.input_layernorm(x)
            q, g = attn.q_proj(x).view(1, n, 16, 512).chunk(2, dim=-1)
            q = attn.q_norm(q).transpose(1, 2)
            k = attn.k_norm(attn.k_proj(x).view(1, n, 4, 256)).transpose(1, 2)
            q, k = hf.apply_rotary_pos_emb(q, k, *rope)
            # Only the last query of each complete 128-token block. No future keys.
            out.update(q=q[0, :, 127::128].transpose(0, 1).contiguous().numpy(),
                       gate=g[0, 127::128].sigmoid().numpy(),
                       k=k[0].contiguous().numpy(), v=attn.v_proj(x).view(n, 4, 256).transpose(0, 1).contiguous().numpy())
        del layer
        gc.collect()
        print(kind, "layer", i+1, round(time.monotonic()-start, 2), "s", flush=True)
    assert all(t in out for t in ("rq", "rk", "rv", "rg", "rb"))
    assert all(np.isfinite(v).all() for v in out.values() if isinstance(v, np.ndarray))
    np.savez(folder / f"{kind}.npz", **out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--length", type=int, default=8192)
    parser.add_argument("--model", type=Path, required=True, help="Local Qwen3.5-9B-Base directory")
    parser.add_argument("--ru", type=Path, nargs="+", required=True, help="Russian text files in order")
    parser.add_argument("--code", type=Path, nargs="+", required=True, help="Code files in order")
    opts = parser.parse_args()
    if opts.length < 4096 or opts.length % 128:
        parser.error("--length must be at least 4096 and divisible by 128")
    torch.set_num_threads(6)
    opts.folder.mkdir(parents=True, exist_ok=True)
    for case in ("ru", "code"):
        trace(case, opts.length, opts.folder, opts.model, getattr(opts, case))
