"""Best baseline score for each benchmark task on a 0 to 1 scale. Reads bench/results.json."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
from plot_style import save  # noqa: E402

GROUPS = {
    "accuracy": "Accuracy",
    "roc_auc": "ROC AUC",
    "r2": "R squared", "avg_r2": "R squared",
    "adjusted_rand": "Adjusted Rand", "adjusted_rand_index": "Adjusted Rand",
    "macro_f1": "Macro F1", "macro_f1_multilabel": "Macro F1",
}
ORDER = ["Accuracy", "ROC AUC", "R squared", "Adjusted Rand", "Macro F1", "Other"]
OTHER_BOUNDED = {"ndcg@10", "concordance_index", "spearman_rho"}


def build():
    rows = json.loads((ROOT / "bench" / "results.json").read_text(encoding="utf-8"))
    best = {}
    count = {}
    for row in rows:
        count[row["task"]] = count.get(row["task"], 0) + 1
        current = best.get(row["task"])
        if current is None or (row["score"] > current["score"] if row["higher_is_better"]
                               else row["score"] < current["score"]):
            best[row["task"]] = row
    tasks = []
    for task, row in best.items():
        if row["metric"] in GROUPS:
            group = GROUPS[row["metric"]]
        elif row["metric"] in OTHER_BOUNDED:
            group = "Other"
        else:
            continue
        tasks.append({"task": task, "metric": row["metric"], "group": group,
                      "best": round(row["score"], 4), "submission": row["submission"]})
    tasks.sort(key=lambda t: (-t["best"], t["task"]))
    every = [{"task": t, "metric": r["metric"], "higher_is_better": r["higher_is_better"],
              "best": round(r["score"], 4), "submission": r["submission"], "submissions": count[t]}
             for t, r in sorted(best.items())]
    return {"total_tasks": len(best), "total_submissions": len(rows), "tasks": tasks, "every_task": every}


def read_data():
    return json.loads((ROOT / "docs" / "img" / "bench_scoreboard.json").read_text(encoding="utf-8"))


def tables(data):
    return {"| Task | Metric | Direction | Best submission | Best score | Submissions |": rows(data)}


def rows(data):
    """Markdown table rows of every task, for docs/05-benchmarks.md."""
    return [f"| `{t['task']}` | `{t['metric']}` | {'higher' if t['higher_is_better'] else 'lower'} "
            f"| `{t['submission']}` | {t['best']:.4f} | {t['submissions']} |" for t in data["every_task"]]


def alt(data):
    tasks = data["tasks"]
    top = sum(t["best"] >= 0.99 for t in tasks)
    low = tasks[-1]
    return (f"Best baseline score for {len(tasks)} of {data['total_tasks']} benchmark tasks on a 0 to 1 scale: "
            f"{top} tasks reach 0.99 or more, and the lowest is {low['task']} at {low['best']:.3f}.")


def draw(fig, theme, data):
    from matplotlib.patches import Patch

    tasks = data["tasks"]
    ax = fig.subplots()
    colour = {g: theme["series"][i] for i, g in enumerate(ORDER)}
    ys = range(len(tasks))
    ax.barh(list(ys), [t["best"] for t in tasks], color=[colour[t["group"]] for t in tasks], height=0.7)
    ax.set_yticks(list(ys), [t["task"] for t in tasks], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.12)
    ax.grid(axis="y", visible=False)
    for y, t in zip(ys, tasks):
        ax.text(t["best"] + 0.01, y, f"{t['best']:.3f}", va="center", fontsize=8)
    ax.set_xlabel("Best baseline score (higher is better)")
    present = [g for g in ORDER if any(t["group"] == g for t in tasks)]
    handles = [Patch(color=colour[g], label=g) for g in present]
    fig.legend(handles=handles, loc="outside lower center", ncols=len(present), fontsize=8)


if __name__ == "__main__":
    save("docs/img/bench_scoreboard", draw, build(), width=7.0, height=7.2)
