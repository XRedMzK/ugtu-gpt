"""Сравнение рекуррентных формул на CPU. Нужен только PyTorch, веса модели не читаются."""
import json
import torch
from torch.nn import functional as F


def check(seed):
    torch.manual_seed(seed)
    length, heads_qk, heads_v, width = 8, 16, 32, 128

    def sample(*shape):
        return torch.randn(*shape, dtype=torch.float64, device="cpu")

    def direction():
        x = F.normalize(sample(length, heads_qk, width), dim=-1)
        return x.repeat_interleave(heads_v // heads_qk, dim=1)

    q, k = direction() / width**0.5, direction()
    v = sample(length, heads_v, width)
    beta = sample(length, heads_v, 1).sigmoid()
    z = sample(length, heads_v) - 2
    rate = sample(heads_v).clamp(-1, 1).exp()
    initial = sample(heads_v, width, width) * 0.01
    reference = sample(length, heads_v, width)

    def run(groups):
        # Сравниваем независимые копии логитов гейта при одном начальном значении.
        a = (z.clone() if groups == 1 else z[..., None].repeat(1, 1, groups)).requires_grad_()
        log_d = -(rate if groups == 1 else rate[:, None]) * F.softplus(a)
        state, outputs = initial, []
        for t in range(length):
            decay = log_d[t].exp()
            if groups == 1:
                decayed = state * decay[:, None, None]
            else:
                decayed = state * decay.repeat_interleave(width // groups, dim=-1)[..., None]
            projection = (k[t][..., None] * decayed).sum(1)
            correction = beta[t] * (v[t] - projection)
            state = decayed + k[t][..., None] * correction[:, None, :]
            outputs.append((q[t][..., None] * state).sum(1))
        y = torch.stack(outputs)
        grad, = torch.autograd.grad((y * reference).sum(), a)
        return y.detach(), state.detach(), grad

    y0, s0, g0 = run(1)
    for groups in [8, 128]:
        y, s, g = run(groups)
        out_error = (y0 - y).abs().max().item()
        state_error = (s0 - s).abs().max().item()
        grad_error = (g.sum(-1) - g0).abs().max().item()
        summed = g.sum(0)
        spread = summed.amax(-1) - summed.amin(-1)
        distinct = int((spread > 1e-10).sum())
        assert max(out_error, state_error, grad_error) < 1e-12 and distinct == heads_v
        yield dict(seed=seed, groups=groups, output_error=out_error, state_error=state_error,
                   gradient_sum_error=grad_error, heads_with_gradient_spread=distinct)


if __name__ == "__main__":
    torch.set_num_threads(1)
    results = [row for seed in (7, 11, 23, 31) for row in check(seed)]
    print(json.dumps(dict(dtype="float64", device="cpu", positions=8, results=results), indent=2))
