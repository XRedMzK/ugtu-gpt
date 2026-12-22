"""Пересчитать результаты H9-FFN-Q1 на CPU без зависимостей и весов."""
import json
from math import comb, isfinite
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def check():
    decision = read("decision.json")
    r = read("results.json")
    assert decision["status"] == "approved" and decision["experiment"] == r["id"]
    f = decision["ffn"]
    d, m = f["input_width"], f["intermediate_width"]
    assert f["name"] == "Dense SwiGLU" and f["activation"] == "silu"
    assert not (f["bias"] or f["router"] or f["sparsification"])
    assert f["gate_proj"] == f["up_proj"] == [d, m]
    assert f["down_proj"] == [m, d]
    assert 3 * d * m == f["parameters_per_layer"]
    assert 3 * d * m * f["num_layers"] == f["parameters_total_ffn"]
    width = r["dense_shared_down_columns"]
    assert width == r["phase_count"] * r["phase_down_columns_per_role"]
    assert width * d * len(r["layers_one_based"]) == r["trainable_per_model"]
    assert r["steps_per_model"] * 3 == r["train_rows"] * r["training_epochs"]
    n = r["eval_rows"]
    assert n == 3 * r["scenarios"] == 24
    print("Веса FFN", f["parameters_total_ffn"], "Обучаемые в опыте", r["trainable_per_model"])
    print("Вариант   | число, JSON, проверка | всего | все три | NLL")
    for name, run in r["runs"].items():
        ok, loss = run["correct_by_item"], run["nll_by_item"]
        assert len(ok) == len(loss) == n and set(ok) <= {0, 1}
        assert all(isfinite(x) and x >= 0 for x in loss)
        roles = [sum(ok[i::3]) for i in range(3)]
        triples = sum(all(ok[i:i+3]) for i in range(0, n, 3))
        print(f"{name:10}  {roles}  {sum(ok)}/{n}  {triples}/8  {mean(loss):.6f}")

    dense, phase = (r["runs"][k] for k in ("dense1152", "phase384"))
    a, b = dense["correct_by_item"], phase["correct_by_item"]
    diff = [i for i in range(n) if a[i] != b[i]]
    assert [i+1 for i in diff] == [row["item"] for row in r["disagreements"]]
    for i, row in zip(diff, r["disagreements"]):
        assert i % 3 == 2
        assert (row["dense1152"] == row["expected"]) == a[i]
        assert (row["phase384"] == row["expected"]) == b[i]
    wins = sum(a[i] for i in diff)
    losses = len(diff) - wins
    tail = sum(comb(len(diff), k) for k in range(min(wins, losses)+1))
    p = min(1.0, 2 * tail / 2**len(diff))
    print("Только Dense", wins, "только PhaseDown", losses, "точное двустороннее p", p)
    print("Снижение среднего NLL у PhaseDown",
          f"{1 - mean(phase['nll_by_item']) / mean(dense['nll_by_item']):.1%}")
    rotated = r["phase384_rotated_full_target_prefix_matches"]
    matched = phase["full_target_prefix_matches"]
    assert len(rotated) == len(matched) == n
    print("Совпадение всех токенов эталона до и после перестановки", sum(matched), sum(rotated))
    cos = [x for group in r["dense1152_gradient_cosines"].values() for x in group]
    assert len(cos) == 3 * r["scenarios"] and all(-1 <= v <= 1 for v in cos)
    print("Косинусы градиентов меньше 0 и меньше −0,05", sum(x < 0 for x in cos),
          sum(x < -.05 for x in cos), "из", len(cos), "среднее", round(mean(cos), 4))


if __name__ == "__main__":
    check()
