"""
Visualize MathTutorBench evaluation results.

Reads:
  - results/<model>.yaml        : task metrics from main benchmark pipeline
  - scaffolding_scores/*.json   : win-rate metrics from the pedagogical reward model

Usage:
  python visualize_results.py                          # auto-discovers all models
  python visualize_results.py --model Qwen3-8B         # specific model
  python visualize_results.py --output my_plot.png     # custom output path
"""

import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import yaml

# ── Canonical metric extraction ──────────────────────────────────────────────

TASK_DISPLAY = {
    "problem_solving":        "Problem\nSolving",
    "socratic_questioning":   "Socratic\nQuestioning",
    "solution_correctness":   "Solution\nCorrectness",
    "mistake_location":       "Mistake\nLocation",
    "mistake_correction":     "Mistake\nCorrection",
    "scaffolding_generation": "Scaffolding\nGeneration",
    "pedagogy_following":     "Pedagogy\nFollowing",
}

TASK_ORDER = list(TASK_DISPLAY.keys())

SKILL_GROUPS = {
    "Expertise":    ["problem_solving", "socratic_questioning"],
    "Diagnostics":  ["solution_correctness", "mistake_location", "mistake_correction"],
    "Scaffolding":  ["scaffolding_generation", "pedagogy_following"],
}

SKILL_COLORS = {
    "Expertise":   "#4C72B0",
    "Diagnostics": "#DD8452",
    "Scaffolding": "#55A868",
}


def primary_metric(task: str, metrics: dict) -> float | None:
    """Return the single most representative metric for each task (0-1 scale)."""
    if task == "problem_solving":
        return metrics.get("accuracy_flexible-extract")
    if task == "socratic_questioning":
        v = metrics.get("bleu")
        return v / 100.0 if v is not None and v > 1 else v  # already 0-1 in current code
    if task == "solution_correctness":
        return metrics.get("f1")
    if task == "mistake_location":
        return metrics.get("f1_weighted")
    if task == "mistake_correction":
        return metrics.get("accuracy")
    if task in ("scaffolding_generation", "pedagogy_following"):
        # Prefer reward-model win_rate; fall back to match score
        if "results" in metrics:
            return metrics["results"].get("win_rate")
        return metrics.get("win_rate") or metrics.get("match")
    return None


# ── Data loading ─────────────────────────────────────────────────────────────

def load_model_scores(results_dir: Path, scaffolding_dir: Path, model_short: str) -> dict:
    """
    Merge task YAML and scaffolding JSON scores for one model.
    Returns {task_name: score} with scores in [0, 1].
    """
    scores = {}

    # Main results YAML
    yaml_path = results_dir / f"results-{model_short}.yaml"
    if yaml_path.exists():
        with open(yaml_path) as f:
            data = yaml.safe_load(f) or {}
        for task, metrics in data.items():
            if task not in TASK_ORDER:
                continue
            v = primary_metric(task, metrics)
            if v is not None:
                scores[task] = v

    # Reward-model JSON files (override/fill scaffolding tasks)
    for json_path in sorted(scaffolding_dir.glob(f"generations-{model_short}-*.json_results.json")):
        # Extract task name: generations-<model>-<task>.json_results.json
        stem = json_path.name  # e.g. "generations-Qwen3-8B-scaffolding_generation.json_results.json"
        inner = stem[len(f"generations-{model_short}-"):]        # "scaffolding_generation.json_results.json"
        task = inner.replace(".json_results.json", "")            # "scaffolding_generation"
        if task not in TASK_ORDER:
            continue
        with open(json_path) as f:
            rm_data = json.load(f)
        win_rate = rm_data.get("win_rate")
        if win_rate is not None:
            scores[task] = win_rate

    return scores


def discover_models(results_dir: Path) -> list[str]:
    return sorted(
        re.sub(r"^results-", "", p.stem)
        for p in results_dir.glob("results-*.yaml")
    )


# ── Plotting ─────────────────────────────────────────────────────────────────

def plot_radar(ax, scores: dict, model_name: str, color: str):
    tasks = TASK_ORDER
    values = [scores.get(t, 0.0) for t in tasks]
    N = len(tasks)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    values_closed = values + [values[0]]
    angles_closed = angles + [angles[0]]

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.plot(angles_closed, values_closed, "o-", linewidth=2, color=color, markersize=4)
    ax.fill(angles_closed, values_closed, alpha=0.15, color=color)
    ax.set_xticks(angles)
    ax.set_xticklabels([TASK_DISPLAY[t] for t in tasks], size=8)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], size=6, color="grey")
    ax.set_title(model_name, size=11, pad=14, fontweight="bold")
    ax.grid(color="grey", linestyle="--", linewidth=0.5, alpha=0.5)


def plot_bar(ax, scores: dict, model_name: str):
    tasks = TASK_ORDER
    values = [scores.get(t, 0.0) for t in tasks]
    labels = [TASK_DISPLAY[t] for t in tasks]
    colors = []
    for t in tasks:
        for skill, members in SKILL_GROUPS.items():
            if t in members:
                colors.append(SKILL_COLORS[skill])
                break

    x = np.arange(len(tasks))
    bars = ax.bar(x, values, color=colors, edgecolor="white", linewidth=0.8, width=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score (0–1)", fontsize=9)
    ax.set_title(f"{model_name} — per-task scores", fontsize=11, fontweight="bold")
    ax.axhline(0.5, color="grey", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)

    for bar, v in zip(bars, values):
        if v > 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.015,
                f"{v:.3f}",
                ha="center", va="bottom", fontsize=7.5,
            )

    legend_patches = [
        mpatches.Patch(color=c, label=s) for s, c in SKILL_COLORS.items()
    ]
    ax.legend(handles=legend_patches, fontsize=8, loc="upper right")


def make_figure(all_scores: dict[str, dict], output_path: Path):
    models = list(all_scores.keys())
    n = len(models)

    fig = plt.figure(figsize=(7 * n, 11))
    fig.suptitle("MathTutorBench Evaluation Results", fontsize=14, fontweight="bold", y=0.98)

    for i, model in enumerate(models):
        scores = all_scores[model]

        # Top row: radar chart
        ax_radar = fig.add_subplot(2, n, i + 1, polar=True)
        color = list(SKILL_COLORS.values())[i % len(SKILL_COLORS)]
        plot_radar(ax_radar, scores, model, color)

        # Bottom row: bar chart
        ax_bar = fig.add_subplot(2, n, n + i + 1)
        plot_bar(ax_bar, scores, model)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Saved: {output_path}")


# ── Summary table ─────────────────────────────────────────────────────────────

def print_summary(all_scores: dict[str, dict]):
    col_w = 26
    header = f"{'Task':<{col_w}}" + "".join(f"{m:>12}" for m in all_scores)
    print("\n" + "=" * len(header))
    print("MathTutorBench Summary")
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    for skill, tasks in SKILL_GROUPS.items():
        print(f"\n[{skill}]")
        for task in tasks:
            row = f"  {TASK_DISPLAY[task].replace(chr(10), ' '):<{col_w - 2}}"
            for scores in all_scores.values():
                v = scores.get(task)
                row += f"{'N/A':>12}" if v is None else f"{v:>12.4f}"
            print(row)

    print("\n[Average]")
    for model, scores in all_scores.items():
        vals = [v for v in scores.values() if v is not None]
        avg = sum(vals) / len(vals) if vals else 0.0
        print(f"  {model}: {avg:.4f}  (over {len(vals)}/7 tasks)")
    print("=" * len(header) + "\n")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    here = Path(__file__).parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir",     default=str(here / "results"),
                        help="Folder containing results-<model>.yaml files")
    parser.add_argument("--scaffolding_dir", default=str(here / "scaffolding_scores"),
                        help="Folder containing reward-model *_results.json files")
    parser.add_argument("--model",           default=None,
                        help="Restrict to a single model short name (e.g. Qwen3-8B)")
    parser.add_argument("--output",          default=str(here / "results" / "benchmark_results.png"),
                        help="Output image path")
    args = parser.parse_args()

    results_dir     = Path(args.results_dir)
    scaffolding_dir = Path(args.scaffolding_dir)

    models = [args.model] if args.model else discover_models(results_dir)
    if not models:
        print("No results-*.yaml files found in", results_dir)
        return

    all_scores = {}
    for model in models:
        scores = load_model_scores(results_dir, scaffolding_dir, model)
        if scores:
            all_scores[model] = scores
        else:
            print(f"WARNING: no scores found for model '{model}', skipping.")

    if not all_scores:
        print("Nothing to plot.")
        return

    print_summary(all_scores)
    make_figure(all_scores, Path(args.output))


if __name__ == "__main__":
    main()
