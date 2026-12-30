"""Check the notebook's metric code against independent calculations. No GPU needed."""
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

NOTEBOOK = Path(__file__).resolve().parents[1] / "When2Call_Qwen3_8B.ipynb"
LABELS = ("tool_call", "request_for_info", "cannot_answer")
ANSWERS = (*LABELS, "direct")


def load_metric_code():
    """Run only the function definitions from the notebook's metrics cell."""
    cells = json.loads(NOTEBOOK.read_text())["cells"]
    source = "".join(next(c for c in cells if c["id"] == "step-09")["source"])
    definitions, marker, _ = source.partition("before, after = metrics")
    assert marker, "The metrics cell changed; update this test."
    scope = {
        "np": np, "defaultdict": defaultdict, "SEED": 42,
        "EVAL_GOLD_LABELS": LABELS, "ANSWERS": ANSWERS,
    }
    exec(definitions, scope)
    return scope["metrics"], scope["paired_intervals"]


def fake_predictions(rng, skill):
    rows = []
    for i in range(300):
        gold = LABELS[i % 3]
        prediction = gold if rng.random() < skill else rng.choice(ANSWERS)
        rows.append({"id": i, "gold": gold, "prediction": prediction, "latency_ms": 1.0})
    return rows


def pct(flags):
    return 100 * np.mean(list(flags))


def macro_f1(rows):
    scores = []
    for label in LABELS:
        hits = sum(r["prediction"] == label == r["gold"] for r in rows)
        precision = hits / sum(r["prediction"] == label for r in rows)
        recall = hits / sum(r["gold"] == label for r in rows)
        scores.append(100 * 2 * precision * recall / (precision + recall))
    return np.mean(scores)


def main():
    metrics, paired_intervals = load_metric_code()
    rng = random.Random(1)
    weak, strong = fake_predictions(rng, 0.4), fake_predictions(rng, 0.9)

    false_call = "false_tool_call_pct_on_non_call_cases"
    for rows in (weak, strong):
        got = metrics(rows)
        called = lambda want: pct(
            r["prediction"] == "tool_call" for r in rows if (r["gold"] == "tool_call") == want
        )
        assert np.isclose(got[false_call], called(False))
        assert np.isclose(got["valid_tool_call_recall_pct"], called(True))
        assert np.isclose(got["accuracy_pct"], pct(r["prediction"] == r["gold"] for r in rows))
        assert np.isclose(got["macro_f1_pct"], macro_f1(rows))

    examples = [{"id": r["id"], "gold": r["gold"], "group": r["id"] // 2} for r in weak]
    interval = paired_intervals(weak, strong, examples)
    low, high = interval["false_call_delta_pp_95pct"]
    assert interval["original_question_groups"] == 150
    assert low < metrics(strong)[false_call] - metrics(weak)[false_call] < high
    assert paired_intervals(weak, weak, examples)["false_call_delta_pp_95pct"] == [0, 0]
    print("Metric checks passed.")


if __name__ == "__main__":
    main()
