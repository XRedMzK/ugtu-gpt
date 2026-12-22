"""Check the design and H9-F1 aggregates offline. No weights or third-party packages."""
import json
from math import comb, isclose
from pathlib import Path

import policy


ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def check_decoder(spec):
    attention = spec["attention"]
    td, gqa = attention["TwinDelta"], attention["full_gqa"]
    stack = attention["cycle"] * attention["repeat"]
    depth, width = spec["num_hidden_layers"], spec["hidden_size"]
    assert len(stack) == depth == spec["ffn"]["num_layers"]
    for key, block in (("TwinDelta", td), ("full_gqa", gqa)):
        assert block["layers"] == [i for i, name in enumerate(stack, 1) if name == key]
    assert len(td["layers"]) == attention["n_recurrent"]
    assert len(gqa["layers"]) == attention["n_full"]
    assert gqa["layers"] == attention["full_layers"] == spec["positional_encoding"]["layers_one_based"]
    assert spec["residual"]["additions"] == 2 * depth
    assert spec["normalization"]["count_on_residual_stream"] == 2 * depth + 1

    vocab = spec["vocabulary"]
    table = vocab["vocab_size"] * width
    assert table == vocab["parameters_per_table"] and not vocab["tie_word_embeddings"]
    # SwiGLU (gate, up, down) and two RMSNorm scales.
    common = 3 * width * spec["ffn"]["intermediate_size"] + 2 * width
    head = gqa["head_dim"]
    q, kv = gqa["num_attention_heads"] * head, gqa["num_key_value_heads"] * head
    # Q, output gate, K, V, output projection and two Q/K norms.
    full = width * (3 * q + 2 * kv) + 2 * head
    pos = spec["positional_encoding"]
    assert head * spec["context"]["rope_parameters"]["partial_rotary_factor"] == pos["rotated_dim"]
    assert pos["rotated_dim"] + pos["nonrotated_dim"] == head

    heads, size = td["num_v_heads_before_split"], td["v_head_dim_before_split"]
    groups = heads * td["parts_per_v_head"]
    assert groups == td["num_value_groups"]
    v = heads * size
    assert v == td["value_projection_size"] == groups * td["group_width"]
    qkv = 2 * td["num_qk_heads"] * td["qk_head_dim"] + v
    # Input projections, output, depthwise convolution, decay, bias and output norm.
    recurrent = width * (qkv + 2 * v + 2 * heads) + td["convolution_kernel"] * qkv + 2 * heads + size
    assert td["gate_delta"]["projection"] == [width, heads + groups]
    assert not td["gate_delta"]["bias"]
    count = spec["parameters"]
    base = 2 * table + width + depth * common + len(td["layers"]) * recurrent + len(gqa["layers"]) * full
    addition = len(td["layers"]) * width * (heads + groups)
    assert base == count["base_text"] and addition == count["twindelta"]
    assert base + addition == count["main_text"]
    mtp = spec["mtp"]
    assert mtp["reuses_input_embedding"] and mtp["reuses_lm_head"]
    extra = mtp["fc_in"] * mtp["fc_out"] + mtp["num_hidden_layers"] * (common + full) + 3 * width
    assert extra == mtp["parameters"] and 2 * extra == mtp["bf16_weight_bytes"]
    assert count["main_text"] + extra == count["with_optional_mtp"]
    print(f"Decoder {base + addition:,} parameters, BF16 {(base + addition) / 2**29:.2f} GiB")

    per_layer = 2 * kv * 2  # K and V in BF16
    assert per_layer * len(gqa["layers"]) == spec["context"]["kv_bytes_per_token"]
    assert per_layer * 131_072 == mtp["extra_kv_bytes_at_131072_bf16"]


def check_budgets(spec):
    ctx, modes = spec["context"], spec["thinking"]
    assert ctx["default"] == policy.WINDOW
    assert ctx["extended_opt_in"] == policy.LONG_WINDOW == ctx["max_position_embeddings"]
    assert modes["profiles"] == policy.PROFILES and modes["default"] == policy.DEFAULT
    assert modes["default_final_reserve_including_stop"] == policy.FINAL
    assert tuple(modes["closure_ids"]) == policy.CLOSE
    assert set(spec["primary_weights"]["eos_ids"]) == policy.STOP
    for mode, limit in policy.PROFILES.items():
        ceiling = modes["max_prompt_tokens_at_default_window"][mode]
        assert ceiling == policy.plan(0, mode).max_input_tokens
        for window in (policy.WINDOW, policy.LONG_WINDOW):
            n = window - limit - policy.FINAL - len(policy.CLOSE)
            assert policy.plan(n, mode, window=window).remaining_thinking == limit
            assert policy.plan(n + limit, mode, spent=limit, window=window).remaining_thinking == 0
            try:
                policy.plan(n + 1, mode, window=window)
            except ValueError:
                pass
            else:
                raise AssertionError(f"Overflow accepted for {mode} at {window}")
        assert policy.gate(limit - 1, 17, limit) == "continue"
        assert policy.gate(limit, 17, limit) == "force"
        assert policy.gate(limit, policy.CLOSE[0], limit) == "natural"
        print(f"{mode:6}  budget {limit:5}  input {ceiling:6}")


def check_pair(row, total, base, chat):
    a, b = row["base_wins"], row["chat_wins"]
    assert a + b + row["ties"] == total and a - b == base - chat
    tail = sum(comb(a + b, i) for i in range(min(a, b) + 1))
    assert isclose(row["exact_two_sided_p"], min(1, 2 * tail / 2**(a + b)))


def check_results(spec, results):
    base, chat = results["base"], results["chat"]
    for donor in (base, chat):
        assert sum(donor["raw_breakdown"].values()) == donor["mc"]
        assert sum(donor["direct"].values()) == donor["total_direct"]
        assert donor["medium_h9"] == donor["h9"][str(policy.PROFILES[policy.DEFAULT])]
        for group, breakdown, size in (("multi", "topics", 24), ("h9", "by_role", 72)):
            for limit, row in donor[group].items():
                assert row["n"] == size == row["natural"] + row["forced"] + row["invalid_end"]
                assert sum(row[breakdown].values()) == row["correct"]
                assert row["max_thinking"] <= int(limit)
                assert isclose(row["mean_thinking"], row["total_thinking"] / size)
        for window, row in donor["context"].items():
            assert row["hits"] == row["single"] + row["updated"]
            assert row["kv_gib"] * 2**30 == int(window) * spec["context"]["kv_bytes_per_token"]
        assert sum(x["n"] for x in donor["neutral"] if x["equal"]) == 1536
    check_pair(results["paired_mc"], 192, base["mc"], chat["mc"])
    for limit, row in results["paired_multi"].items():
        check_pair(row, 24, base["multi"][limit]["correct"], chat["multi"][limit]["correct"])
    for limit, row in results["paired_h9_triples"].items():
        check_pair(row, 24, base["h9"][limit]["solved_triples"], chat["h9"][limit]["solved_triples"])
    print("H9-F1 aggregate checks passed")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable checks")
    profile = read("profile.json")
    check_decoder(profile)
    check_budgets(profile)
    check_results(profile, read("results.json"))
