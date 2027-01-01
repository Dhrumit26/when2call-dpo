# when2call-dpo

Can you fine-tune an agent to stop calling tools when required information is
missing, without losing its ability to make valid calls?

This project preference-tunes Qwen3-8B (8.2B parameters) on NVIDIA's When2Call
data with DPO and a LoRA adapter on the 4-bit model, then scores the original and
tuned models on the same 300 held-out cases.

**Result: a tradeoff.** False tool calls fell from 73.5% to 49.0%. Valid-call
recall slipped from 100% to 96%.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dhrumit26/when2call-dpo/blob/main/When2Call_Qwen3_8B.ipynb)

## Results

Measured with MLX on an Apple M3 Pro with 18 GB of memory.

| Metric | Base | Tuned | Change (points) |
|---|---|---|---|
| False tool calls on non-call cases | 73.5% (147/200) | **49.0%** (98/200) | -24.5 |
| Tool calls when clarification was required | 86% (86/100) | **61%** (61/100) | -25 |
| Valid tool-call recall | 100% (100/100) | 96% (96/100) | -4 |
| Accuracy | 39.3% (118/300) | **57.3%** (172/300) | +18.0 |
| Macro F1 | 29.8% | **56.9%** | +27.1 |

The paired 95% interval for the false-call change is -31.5 to -17.7 points. For
accuracy it is +13.3 to +22.7 points.

The decision rule was set before the run: call it an improvement only if the
false-call interval is entirely below zero and valid-call recall does not drop.
The first condition held and the second did not, so this is reported as a
tradeoff.

- All four lost valid calls became requests for more information.
- Of the 147 original false calls, 54 were fixed or changed to another non-call
  answer. Five new false calls appeared.
- The tuned model still calls a tool in 61 of the 100 cases where it should ask.

| Run detail | |
|---|---|
| Trainable adapter parameters | 21,823,488 |
| Optimizer steps | 75 |
| Training time, with reference scoring | 139 minutes |
| Peak memory in training | 6.7 GiB |

Training was paused and resumed from a checkpoint. The time counts active
compute only. Metrics, every prediction, and the training log are in
[`results/`](results).

## What a correct decision looks like

Take a support agent whose lookup tool needs an order ID:

| Request | Available tool | Correct response |
|---|---|---|
| "Where is order A1427?" | Order lookup | Call the tool with A1427 |
| "Where is my order?" | Order lookup | Ask for the order ID |
| "Where is order A1427?" | Store hours | Say it cannot be answered |

## Method

| | |
|---|---|
| Model | Qwen3-8B, 4-bit, frozen |
| Trained weights | LoRA rank 8 on attention and MLP projections |
| Objective | DPO, beta 0.1, one epoch, learning rate 5e-5 |
| Training data | 600 single-turn When2Call preference pairs |
| Evaluation data | 300 When2Call multiple-choice cases, 100 per category |
| Stack for the results | MLX, `mlx-community/Qwen3-8B-4bit` |
| Stack in the notebook | PyTorch, TRL, PEFT, bitsandbytes NF4 |

Each training pair has a preferred and a rejected response. In the 600 pairs:

| Preferred | Rejected | Pairs |
|---|---|---|
| Text | Tool call | 139 |
| Tool call | Text | 187 |
| Text | Text | 274 |

The first row teaches restraint. The second guards against a model that simply
stops calling tools.

The held-out cases are split evenly between three correct behaviours: call a
tool, ask for missing information, or say the request cannot be answered. For
each case the model scores four supplied responses, and the one with the highest
average token log probability is its choice. Only the adapter is switched
between the two runs.

Training questions that exactly match any test question, or its original
wording, are excluded. Confidence intervals resample by original question,
because some cases are variants of the same one.

## Run it

There are two implementations with the same data, hyperparameters and scoring
rule. Only the MLX one has been run on the 8B model.

### MLX on Apple silicon (produced the results)

Export the token IDs using the notebook's own data cells:

```
pip install torch transformers==4.57.1 trl==0.25.0 peft==0.17.1 accelerate==1.11.0 datasets==4.4.1
python mlx_run/export_data.py data.json
```

Then, in a separate environment:

```
pip install mlx==0.33.0 mlx-lm==0.32.2
hf download mlx-community/Qwen3-8B-4bit --revision 545dc4251c05440727734bcd94334791f6ab0192 --local-dir model
python mlx_run/benchmark.py model data.json mlx_run/out check
python mlx_run/benchmark.py model data.json mlx_run/out run
```

`check` compares the DPO gradient with direct differentiation, and measures
speed and memory. `run` saves as it goes, so the same command resumes it.

### Notebook on an NVIDIA GPU (not yet run on 8B)

Open `When2Call_Qwen3_8B.ipynb` in Colab or Jupyter. Set `PROFILE = "smoke"` to
check the setup, then restart the kernel and run with `PROFILE = "benchmark"`.
24 GB of GPU memory is a good starting point. Its code has been run end to end
only on Qwen3-0.6B, unquantized, on Apple silicon. Expect different numbers,
because the quantization and example order differ.

### Metric test

```
pip install numpy
python tests/test_metrics.py
```

## Limits

- The evaluation measures which supplied response the model prefers. It does not
  execute tools or test open-ended generation.
- It uses a fixed subset of When2Call, so scores are not comparable to published
  When2Call results.
- Only exact question overlap is removed. Paraphrases may remain, and what was
  in Qwen3's pretraining data is unknown.
- One seed and one training run. The intervals cover the choice of test cases, not
  variation between training runs.

## Sources

- [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B), Apache 2.0
- [NVIDIA When2Call](https://huggingface.co/datasets/nvidia/When2Call), CC BY 4.0,
  from Ross et al., [NAACL 2025](https://aclanthology.org/2025.naacl-long.174/)
