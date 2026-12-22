"""Гидрогениум 9B. Расчёт параметров и тест SwiGLU на CPU без весов модели."""
import argparse
import json


def sizes():
    # Размеры текстового декодера Qwen3.5-9B-Base. Визуальный энкодер и MTP исключены.
    d, f, vocab, layers = 4096, 12288, 248320, 32
    locations = list(range(4, layers + 1, 4))
    n = len(locations)
    q, kv, head = 16, 4, 256
    keys, values, width, conv = 16, 32, 128, 4

    # GDN: QKV, выходной гейт, выход, a, beta, свёртка, A_log, dt_bias и норма.
    qkv = (2 * keys + values) * width
    gdn = d * (qkv + 2 * values * width + 2 * values) + conv * qkv + 2 * values + width
    # В полном внимании есть выходной гейт и две нормы для Q и K.
    gqa = d * head * (3 * q + 2 * kv) + 2 * head
    dense = (2 * d * vocab + (2 * layers + 1) * d + layers * 3 * d * f
             + (layers - n) * gdn + n * gqa)
    assert dense == 8_953_803_264
    active = dense - d * (vocab - 1)  # одна строка входной таблицы и вся LM Head

    def variant(shared, experts, width, top_k):
        router = n * d * experts

        def change(count):
            return router + n * 3 * d * (shared + count * width - f)

        total = dense + change(experts)
        used = active + change(top_k)
        assert total - used == (vocab - 1) * d + n * 3 * d * width * (experts - top_k)
        return dict(shared=shared, experts=experts, expert_width=width, top_k=top_k,
                    router_parameters=router, active_width=shared + top_k * width,
                    total=total, active=used, bf16_extra_mib=2 * change(experts) / 2**20,
                    active_change_pct=round(100 * change(top_k) / active, 4))

    cases = dict(clone128=variant(f - 128, 4, 128, 2),
                 clone512=variant(f - 512, 4, 512, 2),
                 split512=variant(f - 8 * 512, 8, 512, 2))
    return dict(reference="Qwen3.5-9B-Base text shapes, no MTP or vision",
                dense_total=dense, dense_active=active,
                hybrid_layers_one_based=locations, cases=cases)


def run_toy(torch, seed):
    rng = torch.Generator(device="cpu").manual_seed(seed)

    def sample(*shape):
        return torch.randn(*shape, generator=rng, dtype=torch.float64, device="cpu")

    # Маленький FFN со входом 16 и промежуточной шириной 48.
    x = sample(64, 16)
    gate, up, down_t = sample(3, 48, 16) / 4

    def swiglu(g, u, dt):
        return (torch.nn.functional.silu(x @ g.T) * (x @ u.T)) @ dt

    def part(a, b):
        return swiglu(gate[a:b], up[a:b], down_t[a:b])

    original = part(0, 48)
    # Копии. Для наглядности считаем все четыре выхода и выбираем два на позицию.
    router = torch.nn.functional.normalize(gate[:4], dim=1).requires_grad_()
    logits, indices = (x @ router.T).topk(2, dim=-1)
    weights = logits.softmax(dim=-1)
    copies = down_t[40:].repeat(4, 1, 1).requires_grad_()
    outputs = torch.stack([swiglu(gate[40:], up[40:], dt) for dt in copies], dim=1)
    chosen = outputs[torch.arange(len(x))[:, None], indices]
    hybrid = part(0, 40) + (weights[..., None] * chosen).sum(dim=1)

    # Берём производные одной скалярной функции. Обновлений параметров нет.
    scalar = (hybrid * sample(*hybrid.shape)).mean()
    dr, de = torch.autograd.grad(scalar, (router, copies))
    torch.testing.assert_close(hybrid, original, atol=1e-12, rtol=0)
    assert dr.abs().max() < 1e-12
    distinct = bool(torch.pdist(de.flatten(1)).min() > 0)
    assert torch.unique(indices).numel() == 4 and distinct

    # Непересекающиеся срезы. Все восемь суммируются с единичным весом.
    blocks = torch.stack([part(i, i + 2) for i in range(32, 48, 2)], dim=1)
    torch.testing.assert_close(part(0, 32) + blocks.sum(1), original, atol=1e-12, rtol=0)
    # Проверим все 28 пар независимо для каждой позиции.
    pairs = torch.combinations(torch.arange(8), r=2)
    errors = part(0, 32)[:, None] + blocks[:, pairs].sum(2) - original[:, None]
    best = errors.abs().amax(dim=2).amin(dim=1)
    return dict(positions=len(x), output_error=float((hybrid.detach() - original).abs().max()),
                router_derivative=float(dr.abs().max()), distinct=distinct,
                without_match=int((best > 1e-12).sum()))


def check():
    import torch

    torch.set_num_threads(1)
    results = [run_toy(torch, seed) for seed in range(32)]
    return dict(dtype="float64", device="cpu", seeds=len(results),
                positions=sum(r["positions"] for r in results),
                clone_max_abs_error=max(r["output_error"] for r in results),
                clone_max_initial_router_derivative=max(r["router_derivative"] for r in results),
                clone_down_derivatives_pairwise_distinct=all(r["distinct"] for r in results),
                split_positions_without_exact_unscaled_pair=sum(r["without_match"] for r in results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget-only", action="store_true", help="Только расчёт, без PyTorch")
    args = parser.parse_args()
    report = {"budget": sizes()}
    if not args.budget_only:
        report["synthetic_check"] = check()
    print(json.dumps(report, indent=2))
