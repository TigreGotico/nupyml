"""Public classes per library area. Reads docs/api/surface.json."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
from plot_style import save  # noqa: E402

AREAS = {
    "Estimator contract": (["base", "utils", "dummy", "registry", "persistence"], "Base classes, input checks, baseline estimators, the list of public classes and save and load without pickle"),
    "Linear, kernel and nonparametric models": (
        ["linear_model", "svm", "discriminant", "kernel_approximation", "random_projection",
         "gaussian_process", "nonparametric", "ordinal", "isotonic"],
        "Regularised, outlier-resistant and Bayesian linear models, margins, kernels, Gaussian processes, GAMs"),
    "Trees and ensembles": (["tree", "ensemble"], "CART, forests, boosting variants, stacking and mixtures"),
    "Other supervised learning": (
        ["neighbors", "naive_bayes", "multiclass", "multilabel", "semi_supervised", "calibration",
         "active", "imbalance", "meta"],
        "Neighbours, naive Bayes, multi-class and multi-label wrappers, calibration, resampling, active and few-shot learning"),
    "Unsupervised learning": (
        ["cluster", "mixture", "decomposition", "manifold", "cross_decomposition", "covariance", "matrix", "tensor"],
        "Clustering, mixtures, factorisation, embeddings, covariance estimates and low-rank recovery"),
    "Anomaly and drift": (["anomaly", "outlier", "drift"], "Outlier scores, out-of-distribution detection and stream drift detectors"),
    "Data preparation": (
        ["preprocessing", "feature_extraction", "impute", "feature_selection", "encoders", "datasets"],
        "Scalers, encoders, vectorisers, imputers, feature selectors and data sets"),
    "Evaluation and tuning": (
        ["model_selection", "metrics", "pipeline", "explain", "fairness"],
        "Splitters, searches, metrics, pipelines, explanations and fairness measures"),
    "Neural networks": (["nn", "autograd", "gnn"], "The autograd engine, layers, losses, optimizers, architectures and graph networks"),
    "Statistics and probabilistic models": (
        ["stats", "inference", "pgm", "hmm", "causal", "survival", "changepoint", "copula"],
        "Regression with inference, MCMC, conformal prediction, graphical models, causal and survival methods"),
    "Time series and sequences": (["timeseries", "tsclass", "sequence", "signal"], "Forecasting, series classification, sequence taggers, sequence distances and signal transforms"),
    "Text and embeddings": (["text", "topic", "embed"], "Language models, topic models and embeddings"),
    "Export": (["export"], "ONNX files for modules, taggers and estimators, the int16 weight table of a tagger and the NLTK converter"),
    "Graphs and transport": (["graph", "optimal_transport", "metric_learning"], "Graph algorithms, optimal transport and learned distances"),
    "Vision": (["image"], "Descriptors, filters, segmentation and geometry"),
    "Recommendation and ranking": (["recommend", "ranking"], "Matrix factorisation, neural recommenders and learning to rank"),
    "Search and streaming": (["search", "streaming", "patterns"], "Nearest-neighbour indexes, sketches, online learners and pattern mining"),
    "Optimisation and decision making": (["optimize", "evolutionary", "rl"], "Numerical optimisation, evolutionary search and reinforcement learning"),
}


def build():
    surface = json.loads((ROOT / "docs" / "api" / "surface.json").read_text(encoding="utf-8"))
    assigned = [s for subs, _ in AREAS.values() for s in subs]
    assert sorted(assigned) == sorted(surface), sorted(set(surface) ^ set(assigned))
    areas = []
    for name, (subs, summary) in AREAS.items():
        areas.append({"area": name, "subpackages": subs, "summary": summary,
                      "classes": sum(len(surface[s]["class_names"]) for s in subs),
                      "functions": sum(len(surface[s]["function_names"]) for s in subs)})
    areas.sort(key=lambda a: (-a["classes"], a["area"]))
    return {"subpackages": len(surface), "classes": sum(a["classes"] for a in areas), "areas": areas}


def read_data():
    return json.loads((ROOT / "docs" / "img" / "library_map.json").read_text(encoding="utf-8"))


def rows(data):
    """Table rows in the order of ``AREAS``, with no counts: a new class changes no row."""
    order = list(AREAS)
    return [f"| {a['area']} | {', '.join('`' + s + '`' for s in a['subpackages'])} | {a['summary']}. |"
            for a in sorted(data["areas"], key=lambda a: order.index(a["area"]))]


def tables(data):
    return {"| Area | Subpackages | What it holds |": rows(data)}


def alt(data):
    def extreme(rank, count):
        names = [a["area"] for a in data["areas"] if a["classes"] == count]
        return f"{' and '.join(names)} {'has' if len(names) == 1 else 'have'} the {rank}"

    counts = [a["classes"] for a in data["areas"]]
    return (f"Public classes by library area: {extreme('most', max(counts))}, "
            f"and {extreme('fewest', min(counts))}. "
            f"Bars add the public functions of each area.")


def draw(fig, theme, data):
    areas = data["areas"]
    ax = fig.subplots()
    ys = range(len(areas))
    ax.barh(list(ys), [a["classes"] for a in areas], color=theme["series"][0], height=0.7, label="Classes")
    ax.barh(list(ys), [a["functions"] for a in areas], left=[a["classes"] for a in areas],
            color=theme["series"][1], height=0.7, label="Functions")
    ax.set_yticks(list(ys), [a["area"] for a in areas])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    top = max(a["classes"] + a["functions"] for a in areas)
    ax.set_xlim(0, top * 1.18)
    for y, a in zip(ys, areas):
        ax.text(a["classes"] + a["functions"] + top * 0.01, y, f"{a['classes']} + {a['functions']}", va="center")
    ax.set_xlabel("Public classes and functions")
    ax.legend(loc="lower right")


if __name__ == "__main__":
    save("docs/img/library_map", draw, build(), width=7.0, height=5.2)
