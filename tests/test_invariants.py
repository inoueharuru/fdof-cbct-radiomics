"""Synthetic-only checks. No study files, fitting, or training are used."""
from __future__ import annotations

import ast
import math
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]


def functions(relative, names):
    source = (ROOT / relative).read_text(encoding="utf-8")
    tree = ast.parse(source)
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if len(nodes) != len(names):
        raise AssertionError("Requested function not found")
    module = ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[]))
    namespace = {"np": np, "pd": pd, "math": math}
    exec(compile(module, relative, "exec"), namespace)
    return namespace


class Invariants(unittest.TestCase):
    def test_python_files_compile_without_importing_them(self):
        for path in (ROOT / "code").rglob("*.py"):
            with self.subTest(path=path.name):
                compile(path.read_text(encoding="utf-8"), str(path), "exec")

    def test_icc_vectorized_matches_paired_formula(self):
        vector = functions("code/02_radiomics_nested_cv/run_strict_nested_radiomics_v2.py", {"icc2_vectorized"})
        scalar = functions("code/01_extraction_icc/02_extract_features_icc.py", {"icc_two_rater"})
        rng = np.random.default_rng(902)
        a = rng.normal(size=(24, 5))
        b = a + 0.4 + rng.normal(scale=0.15, size=a.shape)
        expected = [scalar["icc_two_rater"](np.column_stack([a[:, i], b[:, i]]))["ICC2"] for i in range(5)]
        np.testing.assert_allclose(vector["icc2_vectorized"](a, b), expected, atol=1e-12)

    def test_base_and_unique_pairwise_design(self):
        dev = functions("code/02_radiomics_nested_cv/run_strict_nested_radiomics_v2.py", {"build_design_matrix"})
        ext = functions("code/08_external_testing/all_label_pipeline/03_predict_locked_radiomics.py", {"build_design_matrix"})
        names = [f"feature{i}" for i in range(10)]
        frame = pd.DataFrame(np.arange(30).reshape(3, 10), columns=names)
        first = dev["build_design_matrix"](frame, names)
        second = ext["build_design_matrix"](frame, names)
        self.assertEqual(first.shape, (3, 55))
        self.assertEqual(sum(name.startswith("interaction__") for name in first), 45)
        self.assertEqual(len(set(first.columns)), 55)
        pd.testing.assert_frame_equal(first, second)

    def test_delong_auc_order_and_ties(self):
        funcs = functions("code/05_figures_statistics/paired_delong_corrected.py", {"midrank", "fast_delong", "paired_delong"})
        y = np.array([0, 1, 0, 1, 1, 0, 1, 0])
        p = np.array([0.1, 0.7, 0.6, 0.5, 0.7, 0.3, 0.8, 0.2])
        q = np.array([0.2, 0.6, 0.6, 0.5, 0.5, 0.4, 0.8, 0.3])
        result = funcs["paired_delong"](y, p, q)
        self.assertAlmostEqual(result["auc_first"], roc_auc_score(y, p))
        self.assertAlmostEqual(result["auc_second"], roc_auc_score(y, q))
        perm = np.array([7, 2, 0, 6, 3, 1, 5, 4])
        shuffled = funcs["paired_delong"](y[perm], p[perm], q[perm])
        self.assertAlmostEqual(result["p_value_two_sided"], shuffled["p_value_two_sided"])


if __name__ == "__main__":
    unittest.main()
