"""Forward-only diagnostics on a frozen donor. Never saves or trains a checkpoint."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer
from transformers.models.qwen3_5 import modeling_qwen3_5 as hf

HERE = Path(__file__).resolve().parent
MODEL = Path(os.environ.get("HYDROGENIUM_MODEL", "Qwen3.5-9B-Base")).expanduser()
INPUTS = Path(os.environ.get("HYDROGENIUM_INPUTS", "inputs")).expanduser()
INDEX = json.loads((MODEL / "model.safetensors.index.json").read_text())["weight_map"]


def load(name, indices=None):
    key = "model.language_model." + name
    with safe_open(MODEL / INDEX[key], framework="pt", device="cpu") as f:
        value = f.get_tensor(key)
        if indices is not None:
            value = value[indices]
        return value.float()


DEV = ('ru', 'code', 'manual', 'ledger')
TEST = ('ru_passages', 'en_passages')
CASES = DEV + TEST
FULL = tuple(range(4, 33, 4))
REC = tuple(i for i in range(1, 33) if i not in FULL)
N = 8192
# Different page alignments at each query. Include all offsets mod 4, mod 16.
LENS = [2048] + [2048 + i*128 + (41*i+23) % 128 + 1 for i in range(47)] + [8192]
CONFIG = hf.Qwen3_5TextConfig(**json.loads((MODEL / "config.json").read_text())["text_config"])
CONFIG._attn_implementation = "eager"
CHUNK = inspect.unwrap(hf.torch_chunk_gated_delta_rule)


def source(name):
    if name not in (*CASES, 'ru_late', 'en_late'):
        raise ValueError(name)
    if name != 'ledger' and (INPUTS / f"{name}.txt").is_file():
        return (INPUTS / f"{name}.txt").read_text(encoding="utf-8")
    if name == 'ledger':
        rng = np.random.default_rng(37588)
        words = ['кварц', 'стекло', 'медь', 'железо', 'бумага', 'алюминий', 'латунь']
        states = {}
        rows = ['Журнал поступлений и исправлений. Последняя запись заменяет все поля партии.']
        for t in range(620):
            if t % 7 == 6:
                lot = int(rng.choice(sorted(states)))
                rows.append(f"— Где сейчас партия №{lot}?\n— {states[lot]}.")
            else:
                lot = int(rng.integers(1, 140))
                record = f"{rng.choice(words)}, склад {rng.integers(10, 99)}, ячейка {rng.integers(100, 999)}"
                rows.append(f"{t:04d} | Партия №{lot} | {record}")
                states[lot] = record
        return '\n'.join(rows)
    if name in ('ru_passages','ru_late'):
        with (INPUTS/'rus_Cyrl.jsonl').open(encoding="utf-8") as f:
            texts = [json.loads(row)['flores_passage'] for row in f]
    elif name in ('en_passages','en_late'):
        import pyarrow.parquet as pq
        texts = pq.read_table(INPUTS/'validation-00000-of-00001.parquet', columns=['passage'])['passage'].to_pylist()
    else:
        raise FileNotFoundError(INPUTS / f"{name}.txt")
    unique = list(dict.fromkeys(texts))
    return '\n\n'.join(unique[300:] if name.endswith('_late') else unique[:300])[:100000]


def tokens(name, n=N):
    tokenizer = Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    ids = tokenizer.encode(source(name), add_special_tokens=False).ids[:n+1]
    if len(ids) != n+1:
        raise ValueError(f"{name} has {len(ids)} tokens, expected at least {n+1}")
    return torch.tensor(ids)


def signature(ids):
    return hashlib.sha256(np.asarray(ids, dtype='<i4').tobytes()).hexdigest()


def layer_at(i, device):
    with torch.device("meta"):
        layer = hf.Qwen3_5DecoderLayer(CONFIG, i-1)
    layer.load_state_dict({k: load(f"layers.{i-1}.{k}").to(device) for k in layer.state_dict()},
                          strict=True, assign=True)
    return layer.eval()


def qkv(layer, x, rope):
    n = x.size(1)
    attn = layer.self_attn
    x = layer.input_layernorm(x)
    q, gate = attn.q_proj(x).view(1, n, 16, 512).chunk(2, dim=-1)
    q = attn.q_norm(q).transpose(1, 2)
    k = attn.k_norm(attn.k_proj(x).view(1, n, 4, 256)).transpose(1, 2)
    q, k = hf.apply_rotary_pos_emb(q, k, *rope)
    v = attn.v_proj(x).view(n, 4, 256).transpose(0, 1)
    return q[0], k[0], v, gate[0].sigmoid()


def dense(q, k, v):
    # Tiled FP32 attention. Four contiguous Q heads per KV group.
    n = q.size(1)
    result = []
    pos = torch.arange(n, device=q.device)
    for start in range(0, n, 256):
        end = min(start + 256, n)
        dots = (q[:, start:end].reshape(4, -1, 256) @ k[:, :end].transpose(-1,-2)) / 16
        dots = dots.view(4, 4, end-start, end)
        dots.masked_fill_(pos[:end] > pos[start:end, None], -torch.inf)
        y = dots.softmax(-1).flatten(1,2) @ v[:, :end]
        result.append(y.view(16, end-start, 256))
    return torch.cat(result, dim=1)


def finish(layer, x, y, gate):
    x = x + layer.self_attn.o_proj((y.transpose(0, 1)*gate).reshape(1, x.size(1), -1))
    return x + layer.mlp(layer.post_attention_layernorm(x))


def save(file, **data):
    arrays = {key: value.contiguous().cpu().numpy() for key, value in data.items()}
    assert all(np.isfinite(v).all() for v in arrays.values())
    np.savez(file, **arrays)


def recurrence(layer, x, rope, file=None, split=False, rule=None):
    original = hf.torch_chunk_gated_delta_rule
    def grouped(q, k, v, g, beta, **kwargs):
        assert not kwargs.get('output_final_state')
        # Two contiguous halves of V with tied gates at transfer.
        y, _ = CHUNK(q,k,v.unflatten(-1,(2,64)).flatten(2,3),
                     g=g.repeat_interleave(2,-1), beta=beta.repeat_interleave(2,-1), **kwargs)
        return y.reshape_as(v), None
    def observe(q, k, v, **kwargs):
        out = CHUNK(q, k, v, **kwargs)
        save(file, rq=q[0, :128], rk=k[0, :128], rv=v[0, :128], rg=kwargs['g'][0, :128],
             rb=kwargs['beta'][0, :128], rout=out[0][0, :128])
        return out
    try:
        hf.torch_chunk_gated_delta_rule = rule or (observe if file else grouped if split else CHUNK)
        return layer(x, position_embeddings=rope)
    finally:
        hf.torch_chunk_gated_delta_rule = original


def inputs(cases, device):
    ids = {c: tokens(c) for c in cases}
    hidden = {c: load('embed_tokens.weight', row[:-1])[None].to(device) for c, row in ids.items()}
    rope = hf.Qwen3_5TextRotaryEmbedding(CONFIG).to(device)(hidden[cases[0]], torch.arange(N, device=device)[None])
    return ids, hidden, rope


@torch.inference_mode()
def trace(folder, device, cases):
    start = time.monotonic()
    folder.mkdir(exist_ok=True, parents=True)
    ids, hidden, rope = inputs(cases, device)
    meta = dict(device=torch.cuda.get_device_name() if device=='cuda' else device, torch=str(torch.__version__),
                dtype='float32', n=N, lengths=LENS, input_sha256={c:signature(seq[:-1]) for c, seq in ids.items()})
    print(meta, flush=True)
    meta['check'] = {}
    ix = torch.tensor(LENS, device=device)-1
    for i in range(1, 33):
        layer = layer_at(i, device)
        for c, x in hidden.items():
            path = folder / f'{c}_{i}.npz'
            if i not in FULL:
                hidden[c] = recurrence(layer, x, rope, path)
            else:
                q,k,v,gate = qkv(layer,x,rope)
                save(path, q=q[:, ix].transpose(0,1), k=k, v=v, gate=gate[ix],
                     prefix_q=q[:, :2048])
                z = finish(layer, x, dense(q,k,v), gate)
                if c == cases[0]:
                    h = 192
                    mask = x.new_full((1,1,h,h), -torch.inf).triu_(1)
                    ref = layer(x[:, :h], position_embeddings=tuple(a[:, :h] for a in rope), attention_mask=mask)
                    e = float((ref-z[:, :h]).norm()/ref.norm())
                    assert e < 2e-5, e
                    meta['check'][i] = e
                hidden[c] = z
        del layer
        print(i, 'elapsed', round(time.monotonic()-start,1), flush=True)
    assert all(torch.isfinite(x).all() for x in hidden.values())
    meta['seconds'] = round(time.monotonic()-start,1)
    (folder/'meta.json').write_text(json.dumps(meta, indent=2)+'\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('--device', default='cuda')
    p.add_argument('--cases', nargs='+', choices=CASES, default=CASES)
    args = p.parse_args()
    torch.set_num_threads(5)
    trace(args.folder, args.device, args.cases)
