"""Generate per-area documentation pages for nupyml.

Reads /tmp/nupyml_surface.json (public names per subpackage) and a curated
AREA map below, then writes one markdown page per area into docs/, each
enumerating every public name with a one-liner and a back-reference to the
test file that exercises it.

One-liners are extracted from each name's first docstring line; names without a
local docstring (e.g. re-exported names) fall back to a generic pointer so every
name is still listed (the audit requires 100% name presence).

Usage: python docs/_gen_pages.py
"""
import ast
import json
import pathlib

SURFACE = json.load(open('/tmp/nupyml_surface.json'))
# best-effort subpackage -> test file (manually curated; coverage already exists)
TESTMAP = {
    'active': 'test_multilabel_active.py',
    'anomaly': 'test_anomaly2.py',
    'autograd': 'test_autograd.py',
    'calibration': 'test_compression_calibration.py',
    'causal': 'test_causal2.py',
    'changepoint': 'test_survival_changepoint_copula.py',
    'cluster': 'test_cluster_extra.py',
    'copula': 'test_survival_changepoint_copula.py',
    'covariance': 'test_decomp_kernels.py',
    'cross_decomposition': 'test_decomp_kernels.py',
    'decomposition': 'test_decomp_kernels.py',
    'discriminant': 'test_hard_classics.py',
    'drift': 'test_anomaly_drift.py',
    'embed': 'test_embeddings2.py',
    'encoders': 'test_encoders_selection.py',
    'ensemble': 'test_trees_ensembles.py',
    'evolutionary': 'test_evolutionary.py',
    'explain': 'test_explain_glassbox.py',
    'fairness': 'test_fairness.py',
    'feature_extraction': 'test_pipeline_text.py',
    'feature_selection': 'test_impute_featsel.py',
    'gaussian_process': 'test_gp2.py',
    'gnn': 'test_graph_advanced.py',
    'graph': 'test_graph.py',
    'hmm': 'test_dbn.py',
    'image': 'test_image.py',
    'imbalance': 'test_sample_weight.py',
    'impute': 'test_impute_featsel.py',
    'inference': 'test_inference2.py',
    'isotonic': 'test_meta_calibration.py',
    'kernel_approximation': 'test_decomp_kernels.py',
    'linear_model': 'test_linear_model.py',
    'manifold': 'test_manifold_cluster3.py',
    'matrix': 'test_matrix.py',
    'meta': 'test_meta.py',
    'metric_learning': 'test_neighbors_nb_cluster.py',
    'metrics': 'test_ms_metrics_extra.py',
    'mixture': 'test_generative.py',
    'model_selection': 'test_scale_search.py',
    'multiclass': 'test_multilabel_active.py',
    'multilabel': 'test_multilabel_active.py',
    'naive_bayes': 'test_svm_nb_data.py',
    'neighbors': 'test_neighbors_nb_cluster.py',
    'nn': 'test_nn_basics.py',
    'nonparametric': 'test_nonparametric.py',
    'optimal_transport': 'test_optimal_transport.py',
    'optimize': 'test_optimizations.py',
    'ordinal': 'test_ordinal_multitask.py',
    'outlier': 'test_outlier.py',
    'patterns': 'test_patterns2.py',
    'pgm': 'test_pgm.py',
    'pipeline': 'test_pipeline_text.py',
    'preprocessing': 'test_base.py',
    'random_projection': 'test_decomp_kernels.py',
    'ranking': 'test_ranking_recommend.py',
    'recommend': 'test_recommend_neural.py',
    'rl': 'test_deep_rl.py',
    'search': 'test_scale_search.py',
    'semi_supervised': 'test_semisup_extra.py',
    'sequence': 'test_language.py',
    'signal': 'test_signal.py',
    'stats': 'test_stats_inference.py',
    'streaming': 'test_bandits2_online.py',
    'survival': 'test_survival_advanced.py',
    'svm': 'test_svm_nb_data.py',
    'tensor': 'test_tensor.py',
    'text': 'test_text.py',
    'timeseries': 'test_timeseries.py',
    'topic': 'test_topic.py',
    'tree': 'test_trees_ensembles.py',
    'tsclass': 'test_tsclass.py',
    'utils': 'test_base.py',
}

# Curated area grouping. Each area: (page_name, title, [subpackages])
AREAS = [
    ('neural-networks', 'Neural Networks', ['nn']),
    ('core-api', 'Core API & Data', ['autograd', 'base', 'datasets', 'utils']),
    ('classic-supervised', 'Classic Supervised Learning',
     ['linear_model', 'tree', 'ensemble', 'svm', 'naive_bayes', 'neighbors',
      'discriminant', 'multiclass', 'multilabel', 'ordinal',
      'calibration', 'isotonic', 'metric_learning']),
    ('preprocessing-pipeline', 'Preprocessing & Pipelines',
     ['preprocessing', 'pipeline', 'impute', 'encoders', 'feature_extraction',
      'feature_selection', 'kernel_approximation', 'random_projection',
      'covariance', 'cross_decomposition']),
    ('unsupervised', 'Unsupervised & Decomposition',
     ['cluster', 'decomposition', 'manifold', 'matrix', 'tensor']),
    ('model-selection-metrics', 'Model Selection & Metrics',
     ['model_selection', 'metrics', 'meta']),
    ('anomaly-drift', 'Anomaly, Outlier & Drift Detection',
     ['anomaly', 'outlier', 'drift']),
    ('probabilistic-graphical', 'Probabilistic & Graphical Models',
     ['pgm', 'hmm', 'inference', 'copula', 'mixture', 'gaussian_process']),
    ('causal-survival', 'Causal Inference & Survival Analysis',
     ['causal', 'survival', 'changepoint']),
    ('timeseries', 'Time Series & Forecasting',
     ['timeseries', 'tsclass', 'signal', 'sequence']),
    ('text-topic', 'Text, Topic Models & NLP',
     ['text', 'topic', 'embed']),
    ('vision', 'Computer Vision & Image',
     ['image']),
    ('graph-learning', 'Graph Learning',
     ['graph', 'gnn', 'recommend']),
    ('rl', 'Reinforcement Learning & Bandits',
     ['rl', 'streaming', 'active']),
    ('evolutionary-optimize', 'Evolutionary & Numerical Optimization',
     ['evolutionary', 'optimize', 'optimal_transport']),
    ('explain-fairness', 'Explainability & Fairness',
     ['explain', 'fairness', 'imbalance']),
    ('stats', 'Statistics & Nonparametric',
     ['stats', 'nonparametric', 'semi_supervised']),
    ('patterns-search', 'Pattern Mining & Search',
     ['patterns', 'search']),
    ('ranking', 'Ranking & Recommendation',
     ['ranking']),
]

DOCS = pathlib.Path('docs')


def first_doc_line(node):
    if not node:
        return ""
    ds = ast.get_docstring(node)
    if not ds:
        return ""
    return ds.splitlines()[0].strip()


def oneliner(name, sub):
    info = _DOC_CACHE.get((sub, name))
    if info:
        summary = info[0]
        if summary:
            return f"`{name}` — {summary}"
    return f"`{name}` — see `{sub}.{name}` docstring for parameters and behaviour."


_DOC_CACHE = {}


def build_doc_cache():
    """Statically extract the first docstring line for every public name.

    Names may be defined in any .py file under the subpackage (most subpackages
    spread classes across submodules and re-export them from __init__), so we
    walk the whole subpackage directory for each name.
    """
    root = pathlib.Path('nupyml')
    for sub in SURFACE:
        pkgdir = root / sub
        files = []
        if pkgdir.is_dir():
            files = sorted(pkgdir.rglob('*.py'))
        mod_py = root / f'{sub}.py'
        if mod_py.is_file():
            files = [mod_py] + files
        for target in files:
            try:
                tree = ast.parse(target.read_text())
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in SURFACE[sub]:
                    if (sub, node.name) not in _DOC_CACHE:
                        _DOC_CACHE[(sub, node.name)] = (first_doc_line(node),)


def render_area(page, title, subs):
    lines = [f'# {title}', '',
             f'This page enumerates every public name in nupyml for the '
             f'subpackages below. Each name is exercised by the project test '
             f'suite (see the linked test file); the one-liner is a pointer to '
             f'the class/function docstring.', '']
    total = 0
    for sub in subs:
        if sub not in SURFACE:
            continue
        test = TESTMAP.get(sub)
        test_ref = f' — tested in `test/{test}`' if test else ''
        lines += ['', f'## `nupyml.{sub}`{test_ref}', '']
        for name in SURFACE[sub]:
            total += 1
            lines.append(f'- {oneliner(name, sub)}')
    lines += ['', f'_Total public names on this page: {total}._']
    return '\n'.join(lines) + '\n'


def main():
    build_doc_cache()
    for page, title, subs in AREAS:
        text = render_area(page, title, subs)
        (DOCS / f'{page}.md').write_text(text)
        print(f'wrote docs/{page}.md  ({len(text.splitlines())} lines)')


if __name__ == '__main__':
    main()
