"""Fit each linear model, naive Bayes class and tagger on dense and on CSR X.

Usage: python benchmarks/sparse_input_report.py

The cases and the comparison come from ``tests/test_sparse_input.py``. For
each class and each sparse format (``csr_matrix``, ``csr_array``) the report
writes the largest absolute difference over the fitted arrays and the
prediction methods, and whether the fit keeps the matrix sparse. Each
sequence tagger fits once on dense float sentences and once on their CSR
copies; a tagger turns every input form into one CSR matrix. The result
goes to ``benchmarks/results/sparse_input.json``. Acceptance (roadmap 1.4):
every difference is at most 1e-10.
"""
import json
import platform
import sys
import warnings
from pathlib import Path

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

from test_sparse_input import (ESTIMATORS, SPARSE_FORMATS, SPARSE_SOLVERS,  # noqa: E402
                               TAGGERS, TOL, fit_both, fit_tagger_both)

OUT = ROOT / "benchmarks" / "results" / "sparse_input.json"


def main():
    warnings.simplefilter("ignore")
    rows = []
    for to_sparse in SPARSE_FORMATS:
        for cls in ESTIMATORS:
            found = fit_both(cls, to_sparse)
            rows.append({
                "class": cls.__name__,
                "format": to_sparse.__name__,
                "fit_keeps_csr": cls.__name__ in SPARSE_SOLVERS,
                "max_abs_difference": max(found.values()),
                "compared": sorted(found),
            })
        for name in TAGGERS:
            found = fit_tagger_both(name, to_sparse)
            rows.append({
                "class": name,
                "format": to_sparse.__name__,
                "fit_keeps_csr": True,
                "max_abs_difference": max(found.values()),
                "compared": sorted(found),
            })
    worst = max(row["max_abs_difference"] for row in rows)
    report = {
        "tolerance": TOL,
        "max_abs_difference": worst,
        "acceptance_passed": worst <= TOL,
        "estimators": len(ESTIMATORS),
        "taggers": len(TAGGERS),
        "versions": {"python": platform.python_version(),
                     "numpy": np.__version__, "scipy": scipy.__version__},
        "results": rows,
    }
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{len(ESTIMATORS) + len(TAGGERS)} models in, {len(rows)} rows out "
          f"({len(SPARSE_FORMATS)} formats); worst difference {worst:.3e}; "
          f"acceptance {'passed' if worst <= TOL else 'FAILED'}")


if __name__ == "__main__":
    main()
