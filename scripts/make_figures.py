"""Draw every README figure from the files in results/. Standard library only.

usage: python scripts/make_figures.py
"""
import json
from collections import Counter
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
metrics = json.loads((ROOT / "results/metrics.json").read_text())
training = json.loads((ROOT / "results/training_log.json").read_text())
base, tuned = (
    [json.loads(line) for line in (ROOT / f"results/predictions_{arm}.jsonl").read_text().splitlines()]
    for arm in ("base", "dpo")
)

W = 880
FONT = "system-ui,-apple-system,'Segoe UI',Helvetica,Arial,sans-serif"
THEMES = {
    "light": dict(bg="#ffffff", panel="#f6f8fa", ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2",
                  muted="#9a9a9a", good="#006c10", bad="#b42324",
                  tool_call="#257de0", request_for_info="#f47230", cannot_answer="#00b894", direct="#f2a600"),
    "dark": dict(bg="#0d1117", panel="#161b22", ink="#efefef", ink2="#9c9c9c", grid="#262c34", axis="#474747",
                 muted="#7d7d7d", good="#53c556", bad="#f07a7b",
                 tool_call="#338ced", request_for_info="#e76624", cannot_answer="#00a888", direct="#d28e05"),
}
ANSWERS = {"tool_call": "Calls a tool", "request_for_info": "Asks for information",
           "cannot_answer": "Says it can't answer", "direct": "Answers directly"}


class Figure:
    def __init__(self, theme, height, title):
        self.c, self.h, self.title, self.parts = THEMES[theme], height, title, []

    def text(self, x, y, s, size=14, color="ink", weight=400, anchor="start"):
        fill = self.c.get(color, color)
        self.parts.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" '
                          f'fill="{fill}" text-anchor="{anchor}">{escape(s)}</text>')

    def line(self, x1, y1, x2, y2, color="grid", width=1, dash=""):
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                          f'stroke="{self.c[color]}" stroke-width="{width}" stroke-linecap="round"{extra}/>')

    def rect(self, x, y, w, h, color, r=4):
        self.parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{r}" fill="{self.c[color]}"/>')

    def dot(self, x, y, color, r=7):
        self.parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{self.c[color]}" '
                          f'stroke="{self.c["bg"]}" stroke-width="2"/>')

    def path(self, points, color, width=2, opacity=1):
        d = "M" + "L".join(f"{x:.1f},{y:.1f}" for x, y in points)
        self.parts.append(f'<path d="{d}" fill="none" stroke="{self.c[color]}" stroke-width="{width}" '
                          f'stroke-linejoin="round" stroke-linecap="round" opacity="{opacity}"/>')

    def heading(self, title, subtitle):
        self.text(24, 34, title, 19, weight=600)
        self.text(24, 57, subtitle, 14, "ink2")

    def svg(self):
        return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {self.h}" width="{W}" height="{self.h}" '
                f'font-family="{FONT}" role="img"><title>{escape(self.title)}</title>'
                f'<rect width="{W}" height="{self.h}" fill="{self.c["bg"]}"/>{"".join(self.parts)}</svg>\n')


def value(arm, key):
    return metrics[arm][key]


def summary(theme):
    f = Figure(theme, 236, "Headline results: false tool calls, valid-call recall and accuracy")
    tiles = [("False tool calls", "false_tool_call_pct_on_non_call_cases", "lower is better", -1),
             ("Valid-call recall", "valid_tool_call_recall_pct", "higher is better", 1),
             ("Overall accuracy", "accuracy_pct", "higher is better", 1)]
    width = (W - 48 - 32) / 3
    for i, (label, key, direction, sign) in enumerate(tiles):
        x, b, t = 24 + i * (width + 16), value("base", key), value("dpo", key)
        f.rect(x, 16, width, 204, "panel", 12)
        f.text(x + 22, 50, label, 16, weight=600)
        f.text(x + 22, 72, direction, 13, "ink2")
        f.text(x + 22, 132, f"{t:.1f}%", 50, weight=650)
        f.text(x + 22, 166, f"was {b:.1f}%", 15, "ink2")
        better = (t - b) * sign > 0
        arrow = "▼" if t < b else "▲"
        f.text(x + 22, 196, f"{arrow} {abs(t - b):.1f} points, {'better' if better else 'worse'}", 15,
               "good" if better else "bad", 600)
    return f


def before_after(theme):
    rows = [("False tool calls", "false_tool_call_pct_on_non_call_cases", "lower is better"),
            ("Calls when it should ask", "tool_call_pct_when_clarification_required", "lower is better"),
            ("Valid-call recall", "valid_tool_call_recall_pct", "higher is better"),
            ("Accuracy", "accuracy_pct", "higher is better"),
            ("Macro F1", "macro_f1_pct", "higher is better")]
    f = Figure(theme, 438, "Every metric before and after tuning")
    f.heading("Every metric, before and after", "Same 300 held-out cases. Percent.")
    f.dot(650, 30, "muted")
    f.text(663, 35, "Original", 14, "ink2")
    f.dot(744, 30, "tool_call")
    f.text(757, 35, "Tuned", 14, "ink2")
    x0, x1, top = 250, 830, 92
    sx = lambda v: x0 + (x1 - x0) * v / 100
    bottom = top + 60 * len(rows)
    for v in range(0, 101, 25):
        f.line(sx(v), top, sx(v), bottom, "axis" if v == 0 else "grid")
        f.text(sx(v), bottom + 22, f"{v}%", 13, "ink2", anchor="middle")
    for i, (label, key, direction) in enumerate(rows):
        y, b, t = top + 30 + 60 * i, value("base", key), value("dpo", key)
        f.text(24, y - 2, label, 15, weight=600)
        f.text(24, y + 17, direction, 13, "ink2")
        f.line(sx(b), y, sx(t), y, "axis", 2)
        f.dot(sx(b), y, "muted")
        f.dot(sx(t), y, "tool_call")
        side = 1 if t > b else -1
        near = abs(sx(t) - sx(b)) < 60
        f.text(sx(t) + 14 * side, y + 5, f"{t:.1f}", 14, weight=600, anchor="start" if side > 0 else "end")
        if near:
            f.text(sx(b), y - 13, f"{b:.1f}", 14, "ink2", anchor="middle")
        else:
            f.text(sx(b) - 14 * side, y + 5, f"{b:.1f}", 14, "ink2", anchor="end" if side > 0 else "start")
    return f


def behaviour(theme):
    groups = [("Should call a tool", "tool_call"), ("Should ask for information", "request_for_info"),
              ("Should say it can't answer", "cannot_answer")]
    f = Figure(theme, 440, "What the model chose in each type of case, before and after tuning")
    f.heading("What the model chose in each type of case", "100 held-out cases per group. Number of cases.")
    x = 24
    for key, name in ANSWERS.items():
        f.rect(x, 78, 12, 12, key, 3)
        f.text(x + 19, 89, name, 14, "ink2")
        x += 44 + 6.9 * len(name)
    x0, scale = 108, (W - 24 - 108) / 100
    for g, (title, gold) in enumerate(groups):
        y = 124 + g * 104
        f.text(24, y, title, 15, weight=600)
        for r, (arm, name) in enumerate((("base", "Original"), ("dpo", "Tuned"))):
            top, x = y + 14 + r * 32, x0
            f.text(24, top + 17, name, 14, "ink2")
            for key in ANSWERS:
                n = metrics[arm]["confusion"][gold][key]
                if not n:
                    continue
                f.rect(x + 1, top, n * scale - 2, 24, key)
                if n >= 4:
                    ink = "#0b0b0b" if key == "direct" else "#ffffff"
                    f.text(x + n * scale / 2, top + 17, str(n), 13, ink, 600, "middle")
                x += n * scale
    return f


def fate(theme):
    pairs = Counter((b["gold"], t["prediction"]) for b, t in zip(base, tuned, strict=True)
                    if b["gold"] != "tool_call" and b["prediction"] == "tool_call")
    total = sum(pairs.values())
    counts = {key: sum(n for (_, p), n in pairs.items() if p == key) for key in ANSWERS}
    names = {"tool_call": "Still calls a tool", "request_for_info": "Now asks",
             "cannot_answer": "Now says it can't", "direct": "Now answers directly"}
    f = Figure(theme, 158, f"What happened to the {total} original false calls after tuning")
    f.heading(f"Where the {total} original false calls went", "Each false call by the original model, grouped by what the tuned model does instead.")
    x, scale = 24, (W - 48) / total
    for key, n in counts.items():
        f.rect(x + 1, 78, n * scale - 2, 28, key)
        if n * scale > 34:
            f.text(x + 11, 97, str(n), 14, "#ffffff", 600)
        x += n * scale
    x = 24
    for key, n in counts.items():
        label = names[key] + (f" ({n})" if n * scale <= 34 else "")
        f.rect(x, 126, 12, 12, key, 3)
        f.text(x + 19, 137, label, 14, "ink2")
        x += 44 + 6.9 * len(label)
    return f


def intervals(theme):
    boot = metrics["paired_bootstrap"]
    rows = [("False tool calls", "false_tool_call_pct_on_non_call_cases", "false_call_delta_pp_95pct"),
            ("Accuracy", "accuracy_pct", "accuracy_delta_pp_95pct")]
    f = Figure(theme, 252, "Change after tuning with 95 percent intervals")
    f.heading("Both changes are clear of zero", "Tuned minus original, in percentage points. Bars are paired 95% bootstrap intervals.")
    x0, x1, top, bottom = 190, 840, 84, 204
    sx = lambda v: x0 + (x1 - x0) * (v + 40) / 80
    for v in range(-40, 41, 20):
        f.line(sx(v), top, sx(v), bottom, "axis" if v == 0 else "grid", 1.5 if v == 0 else 1)
        f.text(sx(v), bottom + 24, f"{v:+d}" if v else "0", 13, "ink2", anchor="middle")
    for i, (label, key, interval) in enumerate(rows):
        y, (low, high) = top + 38 + i * 52, boot[interval]
        delta = value("dpo", key) - value("base", key)
        f.text(24, y + 5, label, 15, weight=600)
        f.line(sx(low), y, sx(high), y, "tool_call", 3)
        f.dot(sx(delta), y, "tool_call", 8)
        f.text(sx(delta), y - 15, f"{delta:+.1f}", 14, weight=600, anchor="middle")
        f.text(sx(low) - 10, y + 5, f"{low:+.1f}", 13, "ink2", anchor="end")
        f.text(sx(high) + 10, y + 5, f"{high:+.1f}", 13, "ink2")
    return f


def learning(theme):
    f = Figure(theme, 348, "DPO training loss over 75 optimizer steps")
    f.heading("Training loss", "DPO loss over 75 steps of 8 pairs. Thin line: each step. Thick line: average of the last 5 steps.")
    x0, x1, top, bottom = 60, 770, 88, 292
    losses = [row["loss"] for row in training]
    sx = lambda s: x0 + (x1 - x0) * (s - 1) / (len(losses) - 1)
    sy = lambda v: bottom - (bottom - top) * v
    for v in (0, 0.25, 0.5, 0.75, 1):
        f.line(x0, sy(v), x1, sy(v), "axis" if v == 0 else "grid")
        f.text(x0 - 10, sy(v) + 5, f"{v:.2f}", 13, "ink2", anchor="end")
    for s in (1, 15, 30, 45, 60, 75):
        f.text(sx(s), bottom + 22, str(s), 13, "ink2", anchor="middle")
    f.text((x0 + x1) / 2, bottom + 44, "Optimizer step", 13, "ink2", anchor="middle")
    f.line(x0, sy(0.6931), x1, sy(0.6931), "ink2", 1.5, "6 4")
    f.text(x1 + 8, sy(0.6931) - 2, "No preference", 12, "ink2")
    f.text(x1 + 8, sy(0.6931) + 14, "0.693", 12, "ink2")
    f.path([(sx(i + 1), sy(v)) for i, v in enumerate(losses)], "tool_call", 1, 0.45)
    smooth = [sum(losses[max(0, i - 4):i + 1]) / len(losses[max(0, i - 4):i + 1]) for i in range(len(losses))]
    f.path([(sx(i + 1), sy(v)) for i, v in enumerate(smooth)], "tool_call", 2.5)
    f.dot(x1, sy(smooth[-1]), "tool_call", 5)
    f.text(x1 + 12, sy(smooth[-1]) + 5, f"{smooth[-1]:.2f}", 14, weight=600)
    return f


if __name__ == "__main__":
    (ROOT / "assets").mkdir(exist_ok=True)
    for draw in (summary, before_after, behaviour, fate, intervals, learning):
        for theme in THEMES:
            (ROOT / f"assets/{draw.__name__}-{theme}.svg").write_text(draw(theme).svg())
    print("Figures written to assets/")
