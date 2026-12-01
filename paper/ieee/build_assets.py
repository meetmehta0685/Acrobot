"""Generate the IEEE paper's figures and tables from the stored raw run records.

Every number in the generated tables comes from results/study/{main,sweep,ablation}
and results/study/tuning_report.json; nothing is typed in by hand.

Run from the repository root:  uv run python paper/ieee/build_assets.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from analysis.stats import bootstrap_ci, iqm  # noqa: E402
from experiments.results import RESULTS_ROOT, load_group  # noqa: E402

OUT = Path(__file__).resolve().parent
FIGURES = OUT / "figures"
GENERATED = OUT / "generated"
SOLVED = -100.0
METHODS = ("q_learning", "dqn", "ppo")
NAMES = {"q_learning": "Tabular Q-learning", "dqn": "DQN", "ppo": "PPO"}
COLOURS = {"q_learning": "#4C72B0", "dqn": "#DD8452", "ppo": "#55A868"}
REMOVED = "#C44E52"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5,
    "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e5e5e5", "grid.linewidth": 0.6, "savefig.bbox": "tight",
    "pdf.fonttype": 42,
})


def thousands(x: float, _position=None) -> str:
    return f"{x / 1000:.0f}k"


def curve(results: list) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    steps = np.asarray(results[0].eval_steps)
    matrix = np.asarray([r.eval_mean for r in results])
    centre = np.asarray([iqm(column) for column in matrix.T])
    bands = np.asarray([bootstrap_ci(column, resamples=1000) for column in matrix.T])
    return steps, centre, bands[:, 0], bands[:, 1]


def style_axis(axis, ylabel: bool = True) -> None:
    axis.axhline(SOLVED, color="#555555", linestyle="--", linewidth=0.8)
    axis.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(thousands))
    axis.set_xlabel("Environment steps")
    axis.set_ylim(-520, -40)
    if ylabel:
        axis.set_ylabel("Evaluation return")


def by_method(group: str) -> dict[str, list]:
    grouped: dict[str, list] = {}
    for result in load_group(group, RESULTS_ROOT):
        grouped.setdefault(result.arm, []).append(result)
    for items in grouped.values():
        items.sort(key=lambda r: r.seed)
    return grouped


def summarise(results: list) -> dict:
    finals = [r.final_mean for r in results]
    solves = [r.steps_to_solve for r in results if r.steps_to_solve is not None]
    low, high = bootstrap_ci(finals)
    return {
        "iqm": iqm(finals), "low": low, "high": high,
        "success": iqm([r.final_success_rate for r in results]),
        "solve": float(np.median(solves)) if solves else None,
        "never": sum(r.steps_to_solve is None for r in results) / len(results),
        "seconds": float(np.mean([r.wall_clock_seconds for r in results])),
        "updates": float(np.mean([r.update_count for r in results])),
    }


def fmt_steps(value: float | None) -> str:
    return "---" if value is None else f"{value / 1000:.0f}k"


def fmt_return(s: dict) -> str:
    return f"${s['iqm']:.1f}$ [${s['low']:.1f}$, ${s['high']:.1f}$]"


def figure_learning(main: dict) -> None:
    figure, axis = plt.subplots(figsize=(3.4, 2.5))
    for method in METHODS:
        steps, centre, low, high = curve(main[method])
        axis.plot(steps, centre, color=COLOURS[method], linewidth=1.5, label=NAMES[method])
        axis.fill_between(steps, low, high, color=COLOURS[method], alpha=0.18, linewidth=0)
    style_axis(axis)
    axis.text(1500, SOLVED + 8, "solved", fontsize=6.5, color="#555555")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, frameon=False, handlelength=1.4)
    figure.savefig(FIGURES / "learning_curves.pdf")
    plt.close(figure)


def figure_seeds(main: dict) -> None:
    figure, axis = plt.subplots(figsize=(3.4, 2.3))
    rng = np.random.default_rng(0)
    for position, method in enumerate(METHODS):
        finals = np.asarray([r.final_mean for r in main[method]])
        jitter = rng.uniform(-0.12, 0.12, size=finals.size)
        axis.scatter(position + jitter, finals, s=14, color=COLOURS[method], zorder=3)
        axis.hlines(iqm(finals), position - 0.25, position + 0.25, color="black", linewidth=1.4, zorder=4)
    axis.axhline(SOLVED, color="#555555", linestyle="--", linewidth=0.8)
    axis.set_xticks(range(len(METHODS)), [NAMES[m] for m in METHODS])
    axis.set_ylabel("Final evaluation return")
    axis.set_ylim(-520, -40)
    axis.grid(axis="x", visible=False)
    figure.savefig(FIGURES / "seed_finals.pdf")
    plt.close(figure)


def figure_sweeps(sweep: dict) -> None:
    panels = (
        ("q_learning", "bins", "Tabular Q-learning\n(bins per dimension)"),
        ("dqn", "target_sync_frequency", "DQN\n(target sync interval, steps)"),
        ("ppo", "clip_ratio", "PPO\n(clip ratio $\\epsilon$)"),
    )
    figure, axes = plt.subplots(1, 3, figsize=(7.1, 2.4), sharey=True)
    for axis, (method, parameter, title) in zip(axes, panels):
        arms = [(arm, results) for arm, results in sweep.items() if arm.startswith(method + ":")]
        arms.sort(key=lambda item: np.prod(item[1][0].spec["params"][parameter])
                  if parameter == "bins" else item[1][0].spec["params"][parameter])
        palette = plt.cm.viridis(np.linspace(0.15, 0.85, len(arms)))
        for colour, (arm, results) in zip(palette, arms):
            value = results[0].spec["params"][parameter]
            label = f"{int(np.prod(value)):,} cells" if parameter == "bins" else f"{value:g}"
            steps, centre, _, _ = curve(results)
            axis.plot(steps, centre, color=colour, linewidth=1.3, label=label)
        style_axis(axis, ylabel=axis is axes[0])
        axis.set_title(title)
        axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, handlelength=1.2,
                    columnspacing=0.8, frameon=False)
    figure.savefig(FIGURES / "sweeps.pdf")
    plt.close(figure)


def figure_ablations(sweep: dict, ablation: dict) -> None:
    pairs = (
        ("ppo", "ppo:clip_ratio=0.3", "ppo:ppo_without_clipping", "PPO without clipping"),
        ("dqn", "dqn:target_sync_frequency=1000", "dqn:dqn_without_target", "DQN without target network"),
    )
    figure, axes = plt.subplots(1, 2, figsize=(3.5, 2.3), sharey=True)
    for axis, (method, full, removed, title) in zip(axes, pairs):
        for results, colour, label in ((sweep[full], COLOURS[method], "full method"),
                                       (ablation[removed], REMOVED, "component removed")):
            steps, centre, low, high = curve(results)
            axis.plot(steps, centre, color=colour, linewidth=1.5, label=label)
            axis.fill_between(steps, low, high, color=colour, alpha=0.15, linewidth=0)
        style_axis(axis, ylabel=axis is axes[0])
        axis.set_title(title, fontsize=7.5)
        axis.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(25_000))
        axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=1, frameon=False, fontsize=6.5)
    figure.savefig(FIGURES / "ablations.pdf")
    plt.close(figure)


def table_main(main: dict) -> list[str]:
    rows = []
    for method in ("q_learning", "dqn", "ppo"):
        s = summarise(main[method])
        rows.append(
            f"{NAMES[method]} & {fmt_steps(s['solve'])} & {fmt_return(s)} & {s['success']:.0%} & "
            f"{s['seconds']:.1f} & {s['updates'] / 1000:.1f}k & {s['never']:.0%} \\\\"
        )
    return [line.replace("%", "\\%") if "\\\\" in line else line for line in rows]


def table_ablation(sweep: dict, ablation: dict) -> list[str]:
    arms = (
        ("PPO (clip $\\epsilon=0.3$)", sweep["ppo:clip_ratio=0.3"]),
        ("\\quad no clipping", ablation["ppo:ppo_without_clipping"]),
        ("DQN (sync 1,000)", sweep["dqn:target_sync_frequency=1000"]),
        ("\\quad no target network", ablation["dqn:dqn_without_target"]),
    )
    rows = []
    for index, (label, results) in enumerate(arms):
        s = summarise(results)
        best = iqm([max(r.eval_mean) for r in results])
        rows.append(f"{label} & {fmt_return(s)} & ${best:.1f}$ & {fmt_steps(s['solve'])} & "
                    f"{s['never']:.0%} \\\\".replace("%", "\\%"))
        if index == 1:
            rows.append("\\addlinespace")
    return rows


def write(name: str, lines: list[str]) -> None:
    (GENERATED / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def report(main: dict, sweep: dict, ablation: dict) -> None:
    """Print the values quoted in the prose so they can be checked against the text."""
    for method in METHODS:
        s = summarise(main[method])
        finals = [round(r.final_mean, 1) for r in main[method]]
        best = [round(max(r.eval_mean), 1) for r in main[method]]
        any_success = sum(any(rate > 0 for rate in r.eval_success_rate) for r in main[method])
        print(method, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in s.items()},
              "finals", finals, "best", best, "seeds_with_any_success", any_success)
    for group in (sweep, ablation):
        for arm, results in sorted(group.items()):
            s = summarise(results)
            print(f"  {arm:38s} iqm {s['iqm']:7.1f}  ci [{s['low']:.1f},{s['high']:.1f}]  "
                  f"best-iqm {iqm([max(r.eval_mean) for r in results]):7.1f}  "
                  f"solve {fmt_steps(s['solve'])}  never {s['never']:.0%}")


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    GENERATED.mkdir(parents=True, exist_ok=True)
    main_runs = by_method("main")
    sweep = by_method("sweep")
    ablation = by_method("ablation")
    figure_learning(main_runs)
    figure_seeds(main_runs)
    figure_sweeps(sweep)
    figure_ablations(sweep, ablation)
    write("table_main.tex", table_main(main_runs))
    write("table_ablation.tex", table_ablation(sweep, ablation))
    tuning = json.loads((RESULTS_ROOT / "tuning_report.json").read_text())
    print("tuning winners:", {m: tuning[m][0]["params"] for m in METHODS})
    report(main_runs, sweep, ablation)


if __name__ == "__main__":
    main()
