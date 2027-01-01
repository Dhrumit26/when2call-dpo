"""DPO on 4-bit Qwen3-8B with MLX: same data, settings and scoring rule as the notebook.

usage: benchmark.py MODEL_DIR DATA_JSON OUT_DIR [check|run]
Every stage saves progress in OUT_DIR, so rerunning the command resumes it.
"""
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_map, tree_unflatten
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
from mlx_lm.tuner.lora import LoRALinear
from mlx_lm.tuner.trainer import grad_checkpoint
from mlx_lm.tuner.utils import linear_to_lora_layers

BETA, LR, ACCUM, WARMUP, CLIP, SEED = 0.1, 5e-5, 8, 0.05, 1.0, 42
RANK, SCALE = 8, 2.0  # scale = alpha / rank = 16 / 8
LABELS = ("tool_call", "request_for_info", "cannot_answer")
ANSWERS = (*LABELS, "direct")
KEYS = [f"self_attn.{k}_proj" for k in "qkvo"] + [f"mlp.{k}_proj" for k in ("gate", "up", "down")]

model_dir, data_path, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
mode = sys.argv[4] if len(sys.argv) > 4 else "run"
out.mkdir(parents=True, exist_ok=True)
mx.random.seed(SEED)
mx.set_wired_limit(int(mx.device_info()["max_recommended_working_set_size"]))
mx.set_cache_limit(1 << 30)

data = json.loads(data_path.read_text())
model, _ = load(model_dir)
model.freeze()
linear_to_lora_layers(model, len(model.layers), {"rank": RANK, "scale": SCALE, "dropout": 0.0, "keys": KEYS})
adapters = [m for _, m in model.named_modules() if isinstance(m, LoRALinear)]
assert len(adapters) == 7 * len(model.layers)
grad_checkpoint(model.layers[0])
mx.eval(model.parameters())


def set_adapter(on):
    for layer in adapters:
        layer.scale = SCALE if on else 0.0


def token_logps(hidden, targets):
    logits = model.lm_head(hidden).astype(mx.float32)
    picked = mx.take_along_axis(logits, targets[..., None], axis=-1)[..., 0]
    return picked - mx.logsumexp(logits, axis=-1)


def response_logp(prompt, answer):
    ids = mx.array([prompt + answer])
    hidden = model.model(ids[:, :-1])[:, len(prompt) - 1:]
    return token_logps(hidden, ids[:, len(prompt):]).sum()


def pair_grad(pair, ref, logp_and_grad):
    """Exact DPO gradient from two single-response passes, which halves peak memory."""
    chosen, g_c = logp_and_grad(pair["p"], pair["c"])
    mx.eval(chosen, g_c)
    rejected, g_r = logp_and_grad(pair["p"], pair["r"])
    mx.eval(rejected, g_r)
    margin = BETA * ((chosen.item() - ref[0]) - (rejected.item() - ref[1]))
    loss = math.log1p(math.exp(-margin)) if margin > -30 else -margin
    weight = -BETA / (1 + math.exp(min(margin, 700)))
    return loss, margin, tree_map(lambda a, b: weight * (a - b), g_c, g_r)


def score(example):
    """Mean token log probability of each answer. The prompt is computed once and reused."""
    cache = make_prompt_cache(model)
    last = model.model(mx.array([example["prompt_ids"]]), cache=cache)[:, -1:]
    scores = {}
    for key in ANSWERS:
        answer = example["choices"][key]
        hidden = last
        if len(answer) > 1:
            hidden = mx.concatenate([last, model.model(mx.array([answer[:-1]]), cache=cache)], axis=1)
        scores[key] = token_logps(hidden, mx.array([answer])).mean().item()
        if len(answer) > 1:
            trim_prompt_cache(cache, len(answer) - 1)
    return scores


def evaluate(name, adapter_on):
    set_adapter(adapter_on)
    path = out / f"predictions_{name}.jsonl"
    done = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    assert all(d["id"] == e["id"] for d, e in zip(done, data["heldout"]))
    with path.open("a") as f:
        for i, example in enumerate(data["heldout"][len(done):], len(done) + 1):
            start = time.perf_counter()
            scores = score(example)
            assert all(map(math.isfinite, scores.values()))
            row = {"id": example["id"], "gold": example["gold"], "prediction": max(scores, key=scores.get),
                   "mean_log_p_by_choice": scores, "latency_ms": (time.perf_counter() - start) * 1000}
            f.write(json.dumps(row) + "\n")
            f.flush()
            done.append(row)
            mx.clear_cache()
            if i % 25 == 0:
                print(f"{name} {i}/{len(data['heldout'])}", flush=True)
    return done


def reference_scores():
    set_adapter(False)
    path = out / "reference.jsonl"
    done = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
    with path.open("a") as f:
        for i, pair in enumerate(data["train"][len(done):], len(done) + 1):
            start = time.perf_counter()
            row = [response_logp(pair["p"], pair[k]).item() for k in "cr"]
            row.append(time.perf_counter() - start)
            f.write(json.dumps(row) + "\n")
            f.flush()
            done.append(row)
            mx.clear_cache()
            if i % 50 == 0:
                print(f"reference {i}/{len(data['train'])}", flush=True)
    return done


def train(reference):
    set_adapter(True)
    order = list(range(len(data["train"])))
    random.Random(SEED).shuffle(order)
    steps = math.ceil(len(order) / ACCUM)
    warmup = math.ceil(steps * WARMUP)
    optimizer = optim.AdamW(learning_rate=0.0, weight_decay=0.0, bias_correction=True)
    optimizer.init(model.trainable_parameters())
    state_path, log = out / "train_state.json", []
    if state_path.exists():
        log = json.loads(state_path.read_text())
        model.load_weights(str(out / f"adapter_{len(log)}.safetensors"), strict=False)
        optimizer.state = tree_unflatten(list(mx.load(str(out / f"optimizer_{len(log)}.safetensors")).items()))
    logp_and_grad = nn.value_and_grad(model, response_logp)
    for step in range(len(log), steps):
        start = time.perf_counter()
        batch, total, losses, margins = order[step * ACCUM:(step + 1) * ACCUM], None, [], []
        for index in batch:
            loss, margin, grad = pair_grad(data["train"][index], reference[index], logp_and_grad)
            total = grad if total is None else tree_map(mx.add, total, grad)
            mx.eval(total)
            mx.clear_cache()
            losses.append(loss)
            margins.append(margin)
        total, norm = optim.clip_grad_norm(tree_map(lambda g: g / len(batch), total), CLIP)
        rate = LR * (step / warmup if step < warmup else (steps - step) / (steps - warmup))
        optimizer.learning_rate = rate
        optimizer.update(model, total)
        mx.eval(model.trainable_parameters(), optimizer.state)
        log.append({"step": step + 1, "loss": float(np.mean(losses)), "margin": float(np.mean(margins)),
                    "accuracy": float(np.mean([m > 0 for m in margins])), "grad_norm": norm.item(), "lr": rate,
                    "seconds": time.perf_counter() - start, "peak_gib": mx.get_peak_memory() / 2**30})
        assert math.isfinite(log[-1]["loss"]) and math.isfinite(log[-1]["grad_norm"])
        print(json.dumps(log[-1]), flush=True)
        if len(log) % 5 == 0 or len(log) == steps:
            mx.save_safetensors(str(out / f"adapter_{len(log)}.safetensors"), dict(tree_flatten(model.trainable_parameters())))
            mx.save_safetensors(str(out / f"optimizer_{len(log)}.safetensors"), dict(tree_flatten(optimizer.state)))
            state_path.write_text(json.dumps(log))
            for old in out.glob("*_*.safetensors"):
                if old.stem.split("_")[-1] != str(len(log)):
                    old.unlink()
    return log


def check():
    """Correctness and speed checks on real cases, before committing to the full run."""
    pairs = sorted(data["train"], key=lambda p: len(p["p"]) + max(len(p["c"]), len(p["r"])))
    short, middle, longest = pairs[0], pairs[len(pairs) // 2], pairs[-1]
    set_adapter(False)
    example = data["heldout"][0]
    cached = score(example)
    for key in ANSWERS:
        answer = example["choices"][key]
        full = response_logp(example["prompt_ids"], answer).item() / len(answer)
        print(f"cached vs full {key}: {cached[key]:.4f} {full:.4f}")
        assert abs(cached[key] - full) < 0.05
    ref = [response_logp(short["p"], short[k]).item() for k in "cr"]
    set_adapter(True)
    logp_and_grad = nn.value_and_grad(model, response_logp)
    loss, margin, _ = pair_grad(short, ref, logp_and_grad)
    print("loss with untrained adapter", loss)
    assert abs(loss - math.log(2)) < 1e-6
    for name, pair in (("median", middle), ("longest", longest)):
        mx.clear_cache()
        mx.reset_peak_memory()
        start = time.perf_counter()
        pair_grad(pair, [0, 0], logp_and_grad)
        size = 2 * len(pair["p"]) + len(pair["c"]) + len(pair["r"])
        print(f"{name}: {size} tokens {time.perf_counter() - start:.1f}s peak {mx.get_peak_memory() / 2**30:.2f} GiB", flush=True)
    # Native half precision has a few percent of rounding noise, so compare gradients in float32.
    model.set_dtype(mx.float32)
    set_adapter(False)
    ref = [response_logp(short["p"], short[k]).item() for k in "cr"]
    set_adapter(True)
    for layer in adapters:
        layer.lora_b = mx.random.normal(layer.lora_b.shape) * 1e-3

    def direct_loss(pair):
        delta = response_logp(pair["p"], pair["c"]) - response_logp(pair["p"], pair["r"]) - (ref[0] - ref[1])
        return -nn.log_sigmoid(BETA * delta)

    value, expected = nn.value_and_grad(model, direct_loss)(short)
    loss, _, got = pair_grad(short, ref, logp_and_grad)
    a, b = (mx.concatenate([g.reshape(-1) for _, g in tree_flatten(t)]) for t in (expected, got))
    error = (mx.linalg.norm(a - b) / mx.linalg.norm(a)).item()
    print(f"direct loss {value.item():.6f} split loss {loss:.6f} relative gradient error {error:.2e}")
    assert error < 1e-3
    print("CHECKS PASSED")


def summarize(base, tuned, log, reference):
    notebook = Path(__file__).resolve().parents[1] / "When2Call_Qwen3_8B.ipynb"
    cell = next(c for c in json.loads(notebook.read_text())["cells"] if c["id"] == "step-09")
    scope = {"np": np, "defaultdict": defaultdict, "SEED": SEED, "EVAL_GOLD_LABELS": LABELS, "ANSWERS": ANSWERS}
    exec("".join(cell["source"]).split("before, after = metrics")[0], scope)
    summary = {
        "framework": f"MLX {mx.__version__}", "hardware": mx.device_info()["device_name"],
        "quantization": "MLX affine 4-bit", "quantized_model": "mlx-community/Qwen3-8B-4bit", **data["meta"],
        "train_pairs": len(data["train"]), "heldout_examples": len(base), "optimizer_steps": len(log),
        "trainable_adapter_parameters": sum(v.size for _, v in tree_flatten(model.trainable_parameters())),
        "train_seconds_including_reference_scoring": sum(r["seconds"] for r in log) + sum(r[2] for r in reference),
        "peak_train_memory_gib": max(r["peak_gib"] for r in log),
        "latency_note": "p95 scoring time reuses the prompt cache, unlike the notebook",
        "base": scope["metrics"](base), "dpo": scope["metrics"](tuned),
        "paired_bootstrap": scope["paired_intervals"](base, tuned, data["heldout"]),
    }
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if mode == "check":
    check()
else:
    base = evaluate("base", False)
    reference = reference_scores()
    log = train(reference)
    tuned = evaluate("dpo", True)
    summarize(base, tuned, log, reference)
    print("RUN COMPLETE")
