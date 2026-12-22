"""Lightweight, training-free tests of individual attention operators. NumPy only."""
import json
import math
import time

import numpy as np


def scale_atk(a):
    # Same squash constants as the local PKDA reference.
    r = np.log(a + 1e-6) + .2
    return np.exp(-math.log(1.5) * r / (1 + np.abs(r)))


def update(s, k, v, decay, erase, write):
    decayed = decay[:, None] * s
    return decayed + np.outer(k, write * v - (erase * k) @ decayed)


def edit():
    # Fixed projections, one head, old read (1,0), new value (0,1).
    s, k, v = np.diag([1., 0.]), np.array([1., 0.]), np.array([0., 1.])
    goal = np.array([.9, .9])
    equal = k @ update(s, k, v, np.ones(2), .5, .5)
    split = k @ update(s, k, v, np.full(2, .95), 1 - .9/.95, .9)
    assert np.allclose(equal, [.5, .5]) and np.allclose(split, goal)
    # Check the nested recurrences on non-scalar keys and varying channel decay.
    rng = np.random.default_rng(375)
    errors = []
    for _ in range(128):
        s = rng.normal(size=(16, 8))
        k = rng.normal(size=16)
        k /= np.linalg.norm(k)
        v = rng.normal(size=8)
        beta = rng.random()
        for a in (np.full(16, rng.random()), rng.random(16)):
            prior = a[:, None] * s
            tied = prior + beta * np.outer(k, v - k @ prior)
            errors.append(np.max(np.abs(tied - update(s, k, v, a, beta, beta))))
    return dict(target=goal.tolist(), tied_best=equal.tolist(), independent=split.tolist(),
                scalar_min_mse=float(np.mean((equal-goal)**2)), gdn2_mse=float(np.mean((split-goal)**2)),
                tied_checks=len(errors), max_equivalence_error=float(max(errors)))


def interference():
    # Same desired write strength along the new key for both operators.
    k = np.ones(2) / math.sqrt(2)
    a = .99 * np.array([8., .05]) + .5*k**2
    m = scale_atk(a)
    kda = .5*k
    pkda = (.5 / (k @ (m*k))) * (m*k)
    assert abs(k @ (pkda-kda)) < 1e-14
    return dict(same_key_gain=float(k @ pkda), kda=kda.tolist(), pkda=pkda.tolist(),
                relative_change_pct=(100*(pkda/kda - 1)).tolist())


def sequence():
    # Stream of unit keys with v=k. Held-out population: uniform unit queries.
    # The ideal map is I. These are forward updates of state only, no fitted parameters.
    d, count, steps = 16, 128, 128
    rng = np.random.default_rng(37509)
    raw = rng.standard_normal((steps, count, d))
    h = np.ones((1, 1))
    while h.shape[0] < d:
        h = np.block([[h, h], [h, -h]])
    h /= math.sqrt(d)
    assert np.allclose(h @ h.T, np.eye(d))
    output = {}
    for case in ("isotropic", "anisotropic", "same_anisotropic_rotated"):
        keys = raw.copy()
        if case != "isotropic":
            keys[..., :4] *= 4
        keys /= np.linalg.norm(keys, axis=-1, keepdims=True)
        if case.endswith("rotated"):
            keys = keys @ h
        S = np.zeros((3, count, d, d))
        a = np.zeros((count, d))
        for k in keys:
            a = .99*a + .5*k**2
            mk = scale_atk(a)*k
            matched = mk / np.sum(mk*k, axis=1, keepdims=True)
            direction = np.stack((k, mk, matched))
            S *= .999
            residual = k - np.einsum("ni,bnij->bnj", k, S)
            S += .5 * direction[..., None] * residual[:, :, None, :]
        errors = ((S-np.eye(d))**2).sum((2, 3))/d
        base, atk, same = errors
        pairs = np.random.default_rng(349).integers(count, size=(4000, count))
        delta = (same-base)[pairs].mean(1)
        fixed_delta = (atk-base)[pairs].mean(1)
        output[case] = dict(tied_baseline=float(base.mean()), pkda_fixed=float(atk.mean()),
                            pkda_equal_gain=float(same.mean()),
                            fixed_change_pct=float(100*(atk.mean()/base.mean()-1)),
                            equal_gain_change_pct=float(100*(same.mean()/base.mean()-1)),
                            paired_delta_equal_gain=float((same-base).mean()),
                            bootstrap95_delta_equal_gain=np.quantile(delta, [.025, .975]).tolist(),
                            paired_delta_fixed=float((atk-base).mean()),
                            bootstrap95_delta_fixed=np.quantile(fixed_delta, [.025, .975]).tolist(),
                            fixed_wins=int((atk < base).sum()),
                            equal_gain_wins=int((same < base).sum()))
    assert np.isclose(output["anisotropic"]["tied_baseline"],
                      output["same_anisotropic_rotated"]["tied_baseline"], atol=1e-13)
    return dict(sequences=count, steps=steps, dimensions=d, cases=output)


def archive():
    # Rank test for a single head and fixed KV dictionary, with 256 distinct queries.
    # Query-dependent routing can choose different subsets of the same dictionary.
    n = 256
    logits = 16 * np.eye(n)
    dense = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    s = np.linalg.svd(dense, compute_uv=False)
    assert np.linalg.matrix_rank(dense) == n
    bounds = {}
    for ratio in (4, 128):
        slots = n//ratio + 128
        bounds[str(ratio)] = dict(slots=slots, min_relative_error=float(
            np.linalg.norm(s[slots:])/np.linalg.norm(s)))
    # Exact if keys inside each group coincide, provided that multiplicity is counted.
    rng = np.random.default_rng(66)
    z = rng.normal(size=32)
    weights = np.exp(np.repeat(z, 4))
    values = rng.normal(size=(128, 16))
    y = np.average(values, axis=0, weights=weights)
    comp = np.average(values.reshape(32, 4, 16).mean(1), axis=0, weights=np.exp(z)*4)
    assert np.max(np.abs(y-comp)) < 1e-12
    return dict(prefix=n, exact_rank=n, lower_bounds=bounds,
                constant_key_compression_error=float(np.max(np.abs(y-comp))))


def sparse():
    # Exact upper bound for selection masks on one query, using original attention mass.
    # GQA has four KV groups, each group has four Q heads.
    n, budget = 8192, 2048
    logits = np.zeros((4, 4, n))
    result = {}

    def run(z):
        p = np.exp(z-z.max(axis=-1, keepdims=True))
        p /= p.sum(axis=-1, keepdims=True)

        def best(block, grouped, recent=0):
            scores = p.reshape(4, 4, n//block, block).sum((1, 3))
            if not grouped:
                scores = scores.sum(0, keepdims=True)
            if recent:
                scores[:, -(recent//block):] = np.inf
            indices = np.argsort(-scores, axis=-1, kind="stable")[:, :budget//block]
            take = np.zeros_like(scores, dtype=bool)
            np.put_along_axis(take, indices, True, axis=1)
            return float((take.repeat(block, axis=1)[:, None] * p).sum(-1).mean())

        m = dict(token_shared=best(1, False), block4_shared=best(4, False),
                 block128_group_local=best(128, True, 128), block4_group=best(4, True),
                 token_group=best(1, True))
        assert m["token_shared"] >= m["block4_shared"]-1e-12
        assert m["block4_group"] >= max(m["block4_shared"], m["block128_group_local"])-1e-12
        assert m["token_group"] >= max(m.values())-1e-12
        return m

    result["uniform"] = run(logits)
    logits[:, :, ::4] = 12.
    result["isolated"] = run(logits)
    logits.fill(0.)
    for group in range(4):
        logits[group, :, group*budget:(group+1)*budget] = 12.
    result["different_groups"] = run(logits)
    assert result["isolated"]["token_shared"] > .999
    assert result["different_groups"]["block4_group"] > .999
    return result


def costs():
    n = 131072
    return dict(context=n, unit="stored main KV entries, main entries per query head, index positions per index head",
                selection=dict(full=[n, n, 0], dsa=[n, 2048, n], qsa=[n, 2048, n//4],
                               msa=[n, 2048, n], csa=[n//4+128, 1024+128, n//4],
                               hca=[n//128+128, n//128+128, 0]),
                gqa_bf16_kv_gib_8_layers=n*8*2*4*256*2/2**30)


def gate_budget():
    # Keep donor projections and output gates. After repeating keys, every value
    # head gets its own erase, write and decay. Only the new gate projections vary.
    h, c, d = 32, 128, 4096
    n = h*c
    delta_decay = 128*(d+n) + n - h*(d+1)
    modes = {"two_dense_gates": 2*n*d, "joint_rank64": 64*(d+2*n)}
    original = 8_953_803_264
    return {name: dict(extra_per_layer=delta_decay + cost - h*d,
                       text_if_all_24=original + 24*(delta_decay + cost - h*d))
            for name, cost in modes.items()}


if __name__ == "__main__":
    start = time.perf_counter()
    res = dict(one_step=edit(), directional=interference(), forward=sequence(), rank=archive(), sparse=sparse(),
               cost=costs(), gate_budget=gate_budget())
    res["elapsed_s"] = round(time.perf_counter()-start, 4)
    print(json.dumps(res, indent=2, allow_nan=False))
