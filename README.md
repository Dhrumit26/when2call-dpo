# when2call-dpo

Can you fine-tune an agent to stop calling tools when required information is
missing, without losing its ability to make valid calls?

This project preference-tunes Qwen3-8B (8.2B parameters) on NVIDIA's When2Call
data with DPO and 4-bit QLoRA, then scores the original and tuned models on the
same 300 held-out cases.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dhrumit26/when2call-dpo/blob/main/When2Call_Qwen3_8B.ipynb)

## Results

**Pending.** The 8B benchmark has not been run yet. It needs an NVIDIA GPU. This
table will be filled from the `metrics.json` that the notebook writes.

| Metric | Base | DPO |
|---|---|---|
| False tool calls on non-call cases | pending | pending |
| Tool calls when clarification was required | pending | pending |
| Valid tool-call recall | pending | pending |
| Macro F1 | pending | pending |

Training time, peak GPU memory, and a paired 95% interval for the change in
false calls will be reported with it.

The decision rule was set before the run. Tuning counts as an improvement only
if the 95% interval for the false-call change is entirely below zero and
valid-call recall does not drop. Otherwise the result is reported as a tradeoff.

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
| Model | Qwen3-8B, 4-bit NF4, frozen |
| Trained weights | LoRA rank 8 on attention and MLP projections |
| Objective | DPO, beta 0.1, one epoch, learning rate 5e-5 |
| Training data | 600 single-turn When2Call preference pairs |
| Evaluation data | 300 When2Call multiple-choice cases, 100 per category |
| Stack | PyTorch, TRL, PEFT, bitsandbytes |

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

1. Open the notebook in Colab, or in Jupyter on a machine with an NVIDIA GPU.
   24 GB of GPU memory is a good starting point.
2. To check the setup first, set `PROFILE = "smoke"`. Restart the kernel before
   running the benchmark.
3. Run all cells with `PROFILE = "benchmark"`.
4. Download the zip that the last cell creates. It holds the adapter,
   `metrics.json`, and every prediction.

The full pipeline has been run end to end on Qwen3-0.6B, unquantized, on Apple
silicon with 16 training pairs. That checks the code. It says nothing about the
8B result, and 4-bit loading on CUDA is still untested.

To check the metric calculations without a GPU:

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
- One seed and one training run.

## Sources

- [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B), Apache 2.0
- [NVIDIA When2Call](https://huggingface.co/datasets/nvidia/When2Call), CC BY 4.0,
  from Ross et al., [NAACL 2025](https://aclanthology.org/2025.naacl-long.174/)
