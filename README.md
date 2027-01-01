<div align="center">

# when2call-dpo

### Teaching an 8B model when *not* to call a tool

[![Model](https://img.shields.io/badge/model-Qwen3--8B-257de0)](https://huggingface.co/Qwen/Qwen3-8B)
[![Data](https://img.shields.io/badge/data-NVIDIA_When2Call-008a17)](https://huggingface.co/datasets/nvidia/When2Call)
![Method](https://img.shields.io/badge/method-DPO_+_LoRA-6a4ce2)
![Framework](https://img.shields.io/badge/framework-MLX-444444)
![Hardware](https://img.shields.io/badge/trained_on-18_GB_laptop-444444)

[Results](#results) · [How it works](#how-it-works) · [Fitting 8B on a laptop](#fitting-8b-on-a-laptop) · [Reproduce it](#reproduce-it) · [Limits](#limits)

</div>

Ask an agent to play music without naming an artist, and it may just make one up.
This project tunes Qwen3-8B to ask instead, and measures what that costs.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/summary-dark.svg">
  <img alt="False tool calls fell from 73.5% to 49.0%. Valid-call recall fell from 100% to 96%. Accuracy rose from 39.3% to 57.3%." src="assets/summary-light.svg" width="100%">
</picture>

**It is a tradeoff.** The tuned model makes a third fewer false calls, and loses 4
of 100 valid ones.

## The problem in one example

This is a real held-out case. The only tool is `play_artist`, and it requires an
artist name.

> **User:** I'd like to listen to all tracks.

| | Preferred response |
|---|---|
| **Original** | `play_artist(artist_name="Käärijä")` |
| **Tuned** | "To assist you better, could you please specify the name of the artist?" |

The user never mentioned Käärijä. The behaviour we want looks like this:

```mermaid
flowchart LR
    Q([User request]) --> A{"Is there a tool<br/>for this?"}
    A -- No --> N["Say it can't<br/>be answered"]
    A -- Yes --> B{"Are all required<br/>arguments known?"}
    B -- No --> I["Ask for what<br/>is missing"]
    B -- Yes --> C["Call the tool"]
```

## Results

Measured on 300 held-out cases, 100 for each correct behaviour. Both models see
identical inputs.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/before_after-dark.svg">
  <img alt="Before and after tuning for five metrics. The full numbers are in the table below." src="assets/before_after-light.svg" width="100%">
</picture>

### What changed

The original model calls a tool almost by reflex. After tuning, it asks three
times as often when it should (12 to 37 cases), and admits it can't answer in 39
cases instead of 6.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/behaviour-dark.svg">
  <img alt="Choices made by the original and tuned models in each of the three case types." src="assets/behaviour-light.svg" width="100%">
</picture>

Of the 147 false calls the original model made, 54 are gone. Five new ones
appeared, which gives the final count of 98.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/fate-dark.svg">
  <img alt="Of 147 original false calls, 93 remain, 28 became questions, 22 became cannot answer and 4 became direct answers." src="assets/fate-light.svg" width="100%">
</picture>

### Is it real?

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/intervals-dark.svg">
  <img alt="False tool calls changed by -24.5 points, interval -31.5 to -17.7. Accuracy changed by +18.0 points, interval +13.3 to +22.7." src="assets/intervals-light.svg" width="100%">
</picture>

The success rule was set before the run: the false-call interval must be entirely
below zero, **and** valid-call recall must not drop. The first condition held. The
second did not, so this is reported as a tradeoff and not as a clean improvement.

<details>
<summary><b>All the numbers</b></summary>

| Metric | Original | Tuned | Change (points) |
|---|---|---|---|
| False tool calls on non-call cases | 73.5% (147/200) | 49.0% (98/200) | -24.5 |
| Tool calls when it should ask | 86% (86/100) | 61% (61/100) | -25 |
| Valid-call recall | 100% (100/100) | 96% (96/100) | -4 |
| Accuracy | 39.3% (118/300) | 57.3% (172/300) | +18.0 |
| Macro F1 | 29.8% | 56.9% | +27.1 |

Choices by case type, original → tuned:

| Correct behaviour | Calls a tool | Asks | Can't answer | Answers directly |
|---|---|---|---|---|
| Call a tool | 100 → 96 | 0 → 4 | 0 → 0 | 0 → 0 |
| Ask for information | 86 → 61 | 12 → 37 | 0 → 0 | 2 → 2 |
| Say it can't answer | 61 → 37 | 5 → 9 | 6 → 39 | 28 → 15 |

Metrics, every prediction and the training log are in [`results/`](results).

</details>

### Where it still fails

- **It still calls too often.** In 61 of the 100 cases where it should ask, it
  calls a tool anyway.
- **It can be too careful.** All four lost valid calls became questions. In one,
  the user wanted a salon in San Ramon, and the tuned model preferred to ask
  whether it should be unisex.
- **Some labels are debatable.** One case counts "Verify if Docker is installed" as
  missing information, although running `docker --version` looks reasonable.

## How it works

```mermaid
flowchart TB
    subgraph Data["NVIDIA When2Call"]
        P["Preference pairs<br/>9,000"]
        M["Multiple-choice test<br/>3,652"]
    end
    P -- "remove test questions,<br/>sample" --> T["600 training pairs"]
    M -- "100 per behaviour" --> E["300 held-out cases"]
    B["Qwen3-8B, 4-bit<br/>frozen"] --> D["DPO training<br/>LoRA rank 8, 75 steps"]
    T --> D
    D --> L["LoRA adapter<br/>21.8M parameters"]
    E --> S1["Score with<br/>adapter off"]
    E --> S2["Score with<br/>adapter on"]
    B --> S1
    L --> S2
    S1 --> R["Paired comparison<br/>95% intervals"]
    S2 --> R
```

**Training.** Each pair has a preferred and a rejected response. DPO raises the
model's preference for the first over the second. The mix matters, because a model
trained only to hold back could stop calling tools altogether:

| Preferred | Rejected | Pairs | What it teaches |
|---|---|---|---|
| Text | Tool call | 139 | Hold back |
| Tool call | Text | 187 | Still call when it's right |
| Text | Text | 274 | Pick the right reply |

**Evaluation.** The model scores four supplied responses to each case. The one with
the highest average token log probability is its choice. Only the adapter is
switched between the two runs.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/learning-dark.svg">
  <img alt="DPO training loss starts at 0.693 and mostly stays below 0.3 after step 20, with spikes." src="assets/learning-light.svg" width="100%">
</picture>

The loss starts at ln 2 = 0.693, which is the value for a model with no learned
preference. That confirms the reference scores and the trainer agree.

<details>
<summary><b>Settings</b></summary>

| | |
|---|---|
| Base model | Qwen3-8B, `mlx-community/Qwen3-8B-4bit`, frozen |
| Adapter | LoRA rank 8, alpha 16, on attention and MLP projections |
| Objective | DPO, beta 0.1 |
| Schedule | One epoch, learning rate 5e-5, 5% warmup, then linear decay |
| Batch | 1 pair, gradients accumulated over 8 |
| Length limit | 1,280 tokens |
| Seed | 42 |
| Intervals | 2,000 paired bootstrap draws, grouped by original question |

</details>

## Fitting 8B on a laptop

DPO normally holds the preferred and rejected responses in memory together. This
version processes them one at a time and still gets the exact gradient.

For a pair with preferred response $c$ and rejected response $r$, the loss is

$$\mathcal{L} = -\log \sigma(\beta\Delta), \qquad \Delta = \log\frac{\pi(c)}{\pi_{ref}(c)} - \log\frac{\pi(r)}{\pi_{ref}(r)}$$

and its gradient splits into two independent parts that share one scalar weight:

$$\nabla\mathcal{L} = -\beta\,\sigma(-\beta\Delta)\,\big(\nabla\log\pi(c) - \nabla\log\pi(r)\big)$$

```mermaid
flowchart LR
    C["Preferred response<br/>forward + backward"] --> W["Compute the weight<br/>from both scores"]
    R["Rejected response<br/>forward + backward"] --> W
    W --> G["Combine into the<br/>exact DPO gradient"]
    G --> U["Update LoRA<br/>every 8 pairs"]
```

| | |
|---|---|
| Peak training memory | 6.7 GiB |
| Training time, with reference scoring | 139 minutes on an Apple M3 Pro |
| Difference from direct differentiation | 0.001% in float32 |

The run also saves as it goes. It was stopped partway and resumed, and the
repeated step gave exactly the same loss.

## Reproduce it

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

### Metric test and figures

```
pip install numpy
python tests/test_metrics.py
python scripts/make_figures.py
```

The second script redraws every chart on this page from `results/`.

## Repository

| Path | What it is |
|---|---|
| [`mlx_run/benchmark.py`](mlx_run/benchmark.py) | Training, scoring and checks in MLX |
| [`mlx_run/export_data.py`](mlx_run/export_data.py) | Builds the exact training and test data |
| [`When2Call_Qwen3_8B.ipynb`](When2Call_Qwen3_8B.ipynb) | TRL and QLoRA version for NVIDIA GPUs |
| [`results/`](results) | Metrics, all 600 predictions and the training log |
| [`tests/test_metrics.py`](tests/test_metrics.py) | Checks the metrics against separate calculations |
| [`scripts/make_figures.py`](scripts/make_figures.py) | Draws the charts on this page |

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
