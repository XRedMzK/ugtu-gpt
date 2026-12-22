"""Расчёт текстовых вариантов по формам тензоров. Python 3.10+, без весов и зависимостей."""
import json
from collections import Counter

D, F, VOCAB = 4096, 12288, 248320
Q, KV, HEAD = 16, 4, 256
KEYS, VALUES, WIDTH = 16, 32, 128
RANK, GROUPS, WINDOW = 128, 8, 8192
# Шаблон трёх рекуррентных слоёв перед каждым GQA.
VARIANTS = {
    "gdn": ("GDN", "GDN", "GDN"),
    "grouped8": ("GDN", "GDN", "Group"),
    "kda8": ("GDN", "GDN", "KDA"),
    "pkda8": ("GDN", "GDN", "PKDA"),
    "mixed": ("GDN", "KDA", "PKDA"),
    "kda24": ("KDA", "KDA", "KDA"),
    "pkda24": ("PKDA", "PKDA", "PKDA"),
}


def calculate():
    qkv = (2 * KEYS + VALUES) * WIDTH
    # QKV, гейт выхода, выход, a, beta, свёртка, A_log, dt_bias и нормализация.
    gdn = D * (qkv + 2 * VALUES * WIDTH + 2 * VALUES) + 4 * qkv + 2 * VALUES + WIDTH
    gqa = D * HEAD * (3 * Q + 2 * KV) + 2 * HEAD  # Q, гейт, O, K, V, нормы Q и K
    base = {
        "embedding_and_lm_head": 2 * VOCAB * D,
        "swiglu": 32 * 3 * D * F,
        "rmsnorm": (2 * 32 + 1) * D,
        "recurrent": 24 * gdn,
        "gqa": 8 * gqa,
    }
    # Общий A_log на V-голову, dt_bias на выход гейта.
    scalar_gate = VALUES * (D + 1)
    grouped_gate = GROUPS * scalar_gate
    kda_gate = D * RANK + RANK * VALUES * WIDTH + VALUES * WIDTH
    atk = 2 * D * VALUES + 3 * VALUES
    extra = {"GDN": 0, "Group": grouped_gate - scalar_gate,
             "KDA": kda_gate - scalar_gate, "PKDA": kda_gate + atk - scalar_gate}
    variants = {}
    for name, triple in VARIANTS.items():
        layers = list((*triple, "GQA")) * 8
        change = sum(extra.get(layer, 0) for layer in layers)
        variants[name] = dict(layers=layers, counts=dict(Counter(layers)), extra=change,
                              parameters=sum(base.values()) + change)
    kv = []
    for n in (8192, 16384, 32768, 65536, 131072, 262144):
        unit = 2 * KV * HEAD * 2 / 2**30  # K и V в BF16, ГиБ на токен одного слоя
        kv.append(dict(tokens=n, global_gib=8*n*unit,
                       hybrid_gib=4*(n+min(n, WINDOW))*unit))
    assert sum(base.values()) == 8_953_803_264
    assert variants["mixed"]["parameters"] == 8_970_646_272
    assert all(v["parameters"] < 9_000_000_000 for v in variants.values())
    return dict(status="architecture_hypotheses", donor="Qwen/Qwen3.5-9B-Base",
                revision="68c46c4b3498877f3ef123c856ecfde50c39f404", teacher="Qwen4-35B-A3B-Q4_K_M",
                hidden=D, ffn=F, vocab_rows=VOCAB, tie_word_embeddings=False,
                recurrent=dict(qk_heads=KEYS, v_heads=VALUES, head_dim=WIDTH, conv=4,
                               kda_rank=RANK, grouped_decay_groups=GROUPS),
                gqa=dict(q_heads=Q, kv_heads=KV, head_dim=HEAD, window_including_current=WINDOW,
                         optional_local_layers_one_based=[4, 12, 20, 28]),
                base=base, per_layer_delta=extra, variants=variants, kv_bf16_batch_1=kv,
                excluded=dict(mtp=243_290_624, vision=456_010_480))


if __name__ == "__main__":
    print(json.dumps(calculate(), indent=2))
