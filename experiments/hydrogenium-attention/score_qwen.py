"""Evaluate the original Qwen activations without fitting any gates or indexers."""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from fla.ops.gated_delta_rule.naive import naive_recurrent_gated_delta_rule as gdn
from fla.ops.kda.naive import naive_recurrent_kda as kda
from fla.ops.gdn2.naive import naive_recurrent_gdn2 as gdn2
from fla.ops.precond_kda.naive import naive_recurrent_precond_kda as pkda

K = 2048


def recurrence(t):
    q, k, v, g, b = [t[s][None] for s in ("rq", "rk", "rv", "rg", "rb")]
    def expand(x):
        return (x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)).repeat_interleave(2, 2)
    q, k = expand(q), expand(k)
    gc = g[..., None].expand_as(k)
    tied = b[..., None].expand_as(k)
    dense = gdn(q, k, v, b, g)[0]
    def err(z):
        return float((z - dense).norm() / dense.norm())
    # Constant ATK gates are diagnostics, not the result of training.
    def precond(x, gain=b):
        return pkda(q, k, v, gc, torch.full_like(g, math.log(.99)),
                    torch.full_like(b, .5), gain, x=x, eps=1e-6, log_atk_scale=-.2)[0]
    # Ablation only. Reweight beta to keep the gain along k approximately fixed.
    # Only use current and past k, with the same sigmoid range as the original.
    accum = torch.zeros_like(k[:, 0])
    ratios = []
    for key in k.unbind(1):
        accum = .99 * accum + .5 * key.square()
        r = (accum + 1e-6).log() + .2
        scale = torch.exp(-math.log(1.5) * r / (1 + r.abs()))
        ratios.append(key.square().sum(-1) / (key.square() * scale).sum(-1).clamp_min(1e-15))
    compensated = b * torch.stack(ratios, 1)
    tests = dict(hf_chunk=err(t["rout"][None]), kda_tied=err(kda(q, k, v, gc, b)[0]),
                 gdn2_tied=err(gdn2(q, k, v, gc, tied, tied)[0]),
                 pkda_neutral=err(precond(1.)), pkda_x150_fixed_atk=err(precond(1.5)),
                 pkda_x150_gain_control=err(precond(1.5, compensated.clamp(0, 1))))
    assert max(tests[k] for k in ("hf_chunk", "kda_tied", "gdn2_tied", "pkda_neutral")) < 2e-5
    return tests, float((compensated > 1).float().mean())


def oracle(p, block, by_group, local=0):
    # Maximize retained probability mass. This uses full attention as an oracle.
    groups, heads, length = p.shape
    assert length % block == K % block == local % block == 0
    score = p.view(groups, heads, length // block, block).sum((1, 3))
    if not by_group:
        score = score.sum(0, keepdim=True)
    if local:
        score[:, -(local // block):] = torch.inf
    chosen = score.topk(K // block, dim=-1).indices
    mask = torch.zeros_like(score, dtype=torch.bool).scatter_(1, chosen, True)
    return mask.repeat_interleave(block, dim=1).expand(groups, length)


def proxy(q, k, block, by_group, local=0, channel_offset=0):
    # No access to full probabilities, values or future keys. One half of each
    # donor head is used throughout. These are control selectors, not checkpoints.
    groups, length, dim = k.shape
    q, k = q[..., channel_offset::2], k[..., channel_offset::2]
    if block == 4:
        k = k.reshape(groups, length // 4, 4, dim // 2).mean(2)
    logits = torch.bmm(q, k.transpose(1, 2)) * (2 / math.sqrt(dim))
    scores = logits.softmax(-1).mean(1)
    if block == 128:
        scores = scores.view(groups, -1, 128).amax(-1)
    if not by_group:
        scores = scores.sum(0, keepdim=True)
    if local:
        scores[:, -(local // block):] = torch.inf
    indices = scores.topk(K // block, dim=-1).indices
    chosen = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, indices, True)
    return chosen.repeat_interleave(block, dim=1).expand(groups, length)


def mean_compression(q, k, v, ratio):
    # Explicit, untrained control with no overlapping windows and no learned pooling.
    # The last 128 tokens are left unchanged and are not duplicated in the archive.
    def pool(x):
        return x[:, :-128].reshape(4, -1, ratio, 256).mean(2)
    keys, values = [torch.cat((pool(x), x[:, -128:]), dim=1) for x in (k, v)]
    logits = torch.bmm(q, keys.transpose(1, 2)) / 16
    logits[..., :-128] += math.log(ratio)  # mass of a block of identical keys
    if ratio == 4 and keys.size(1) > 1024 + 128:
        importance = logits.softmax(-1)[..., :-128].sum((0, 1))
        keep = importance.topk(1024).indices
        mask = torch.zeros_like(importance, dtype=torch.bool)
        mask[keep] = True
        logits[..., :-128].masked_fill_(~mask, -torch.inf)
    return torch.bmm(logits.softmax(-1), values)


def single(t, length):
    assert length % 128 == 0 and length >= K
    i = length // 128 - 1
    q, gate = [t[key][i].view(4, 4, 256).double() for key in ("q", "gate")]
    k, v = [t[key][:, :length].double() for key in ("k", "v")]
    proposals = {}
    for j in (0, 1):
        for name, block, by_group, local in (
                ("tokens", 1, False, 0), ("shared4", 4, False, 0),
                ("group128max", 128, True, 128), ("group4", 4, True, 0),
                ("group4local", 4, True, 128)):
            proposals[f"proxy{j}_{name}"] = proxy(q, k, block, by_group, local, j)
    p = (torch.bmm(q, k.transpose(1, 2)) / 16).softmax(-1)
    direct = torch.bmm(p, v)
    fixed = torch.arange(length).expand(4, -1)
    masks = {
        "window": fixed >= length - K,
        "first128_last1920": (fixed < 128) | (fixed >= length - K + 128),
        "token_shared_DSA": oracle(p, 1, False),
        "block4_shared_QSA": oracle(p, 4, False),
        "block128_group_local_MSA": oracle(p, 128, True, 128),
        "block4_group": oracle(p, 4, True),
        "block4_group_local128": oracle(p, 4, True, 128),
        "token_group": oracle(p, 1, True),
        **proposals,
    }
    out = {"full": (direct * gate).flatten().float()}
    mass = {}
    for name, mask in masks.items():
        assert (mask.sum(-1) == K).all()
        scores = p * mask[:, None, :]
        kept = scores.sum(-1, keepdim=True)
        assert (kept > 0).all()
        y = torch.bmm(scores / kept, v)
        out[name] = (y * gate).flatten().float()
        mass[name] = float(kept.mean())
        # Exact worst-case certificate with the measured value norm per KV group.
        radius = v.norm(dim=-1).amax(dim=-1)[:, None]
        assert ((y-direct).norm(dim=-1) <= 2 * radius * (1-kept.squeeze(-1)) + 1e-9).all()
    assert mass["token_shared_DSA"] + 1e-12 >= mass["block4_shared_QSA"]
    assert mass["block4_group"] + 1e-12 >= mass["block4_shared_QSA"]
    assert mass["block4_group"] + 1e-12 >= mass["block4_group_local128"]
    assert mass["block4_group_local128"] + 1e-12 >= mass["block128_group_local_MSA"]
    assert mass["token_group"] + 1e-12 >= max(mass.values())
    for j in (0, 1):
        for approx, bound in (("tokens", "token_shared_DSA"), ("shared4", "block4_shared_QSA"),
                              ("group128max", "block128_group_local_MSA"),
                              ("group4", "block4_group"), ("group4local", "block4_group_local128")):
            assert mass[f"proxy{j}_{approx}"] <= mass[bound] + 1e-12
    if length > K:
        for ratio in (4, 128):
            out[f"mean{ratio}"] = (mean_compression(q, k, v, ratio) * gate).flatten().float()
    return mass, out


def evaluate(file, proj):
    with np.load(file, allow_pickle=False) as z:
        ids = str(z["ids_sha256"])
        t = {name: torch.from_numpy(z[name]) for name in z if name != "ids_sha256"}
    tests, clipped = recurrence(t)
    stop = t["k"].size(1)
    assert stop >= 4096
    lengths = list(range(K + 128, stop + 1, 128))
    control, eq = single(t, K)
    assert all(abs(m-1.) < 1e-12 for m in control.values())
    assert all(torch.allclose(y, eq["full"]) for y in eq.values())
    rows = [single(t, n) for n in lengths]
    names = list(rows[0][1])
    stack = torch.stack([torch.stack([row[1][name] for name in names]) for row in rows])
    projected = torch.nn.functional.linear(stack, proj)
    error = (projected - projected[:, 0:1]).double().square().sum(2)
    ref = projected[:, 0].double().square().sum(1)
    def summary(ids):
        return {name: dict(mass_pct=100*np.mean([rows[j][0][name] for j in ids])
                           if name in rows[0][0] else None,
                           projected_relative_l2_pct=100*float((error[ids, i].sum()/ref[ids].sum()).sqrt()))
                for i, name in enumerate(names) if name != "full"}
    # A separate long-range slice reduces the bias of near-dense short prefixes.
    return dict(token_sha256=ids, first_layer_relative_l2=tests, gain_clipped_fraction=clipped, prefix_lengths=lengths,
                all_queries=summary(list(range(len(rows)))),
                long_queries=summary([i for i, n in enumerate(lengths) if n >= min(stop, 6144)]),
                per_prefix=[dict(length=n, scores=summary([i])) for i, n in enumerate(lengths)])


def macro(result, subset):
    methods = ["window", "first128_last1920", "token_shared_DSA", "block4_shared_QSA",
               "block128_group_local_MSA", "block4_group", "block4_group_local128", "token_group",
               "tokens", "shared4", "group128max", "group4", "group4local", "mean4", "mean128"]
    output = {}
    for method in methods:
        rows = []
        for trace in result.values():
            scores = trace[subset]
            keys = [method] if method in scores else [f"proxy{i}_{method}" for i in (0, 1)]
            rows.extend(scores[key] for key in keys)
        output[method] = {k: float(np.mean([r[k] for r in rows])) if val is not None else None
                          for k, val in rows[0].items()}
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--model", type=Path, required=True, help="Local Qwen3.5-9B-Base directory")
    args = parser.parse_args()
    torch.set_num_threads(3)
    start = time.monotonic()
    key = "model.language_model.layers.3.self_attn.o_proj.weight"
    index = json.loads((args.model / "model.safetensors.index.json").read_text())["weight_map"]
    with safe_open(args.model / index[key], framework="pt", device="cpu") as f:
        proj = f.get_tensor(key).float()
    with torch.inference_mode():
        result = {kind: evaluate(args.folder / f"{kind}.npz", proj) for kind in ("ru", "code")}
    print(json.dumps(dict(budget=K, reference="block 4, full GQA, after gate and O projection",
                          method="oracle masks + even/odd donor proxies + mean compression controls",
                          macro_all=macro(result, "all_queries"), macro_long=macro(result, "long_queries"),
                          traces=result,
                          elapsed_s=round(time.monotonic()-start, 3)), indent=2, allow_nan=False))
