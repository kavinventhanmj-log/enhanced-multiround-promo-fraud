"""Regression tests for the protocol-correctness fixes.

Each test here pins down a specific defect that silently changed what the
benchmark measured. They are written as tests rather than notes because every
one of them produced a *plausible* number: nothing crashed, nothing looked
wrong, and in two cases the result was better than the reference.

1. ``augment_round_split`` must span the temporal window. The default was 3
   with W=7, which collapsed 4 of the 7 masked window views onto the same
   tensor and left the temporal half of the embedding near-constant.
2. ``RT-f1_0_end`` must be the *last* retention value. The aggregator used to
   append both the round-0 measurement and the final-round measurement, so it
   averaged 2N values and reported a number the paper's definition does not
   produce.
3. ``next_round()`` returns a tuple. One call site forgot to unpack it, so
   ``mark_predicted`` received a tuple and the greedy adversary never saw the
   model's decisions at all.
4. The AMDL weights must be estimable from an external validation split, so
   the adaptive layer adapts on the round's own val set rather than on an
   unrelated sliding window.
5. Every metric record must carry precision and AUC. Recall alone is
   unfalsifiable because it is bought by lowering the threshold; three
   numbers in the conference paper were unsourced for exactly this reason.
"""
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "benchmark" / "core"))
sys.path.insert(0, str(ROOT / "scripts" / "benchmark" / "ablation"))
sys.path.insert(0, str(ROOT / "scripts" / "benchmark" / "reporting"))

from backend.research.adversarial.scenario import AdversarialScenario  # noqa: E402


def _toy_graph(n=200, d=4, seed=0):
    rng = np.random.default_rng(seed)
    src = rng.integers(0, n, size=600)
    dst = rng.integers(0, n, size=600)
    label = (rng.random(n) < 0.3).astype(int)
    if label.sum() == 0:
        label[:5] = 1
    return {"features": rng.random((n, d)), "edge_index": np.vstack([src, dst]),
            "label": label}


class TestReAgeWindow(unittest.TestCase):
    """augment_round_split must default to round_window + 1."""

    def test_split_follows_window_by_default(self):
        for window in (3, 5, 7):
            s = AdversarialScenario(_toy_graph(), {"round_window": window})
            self.assertEqual(
                s.augment_round_split, window + 1,
                f"W={window}: split must be W+1 so age spans [0, W]")

    def test_age_spans_the_whole_window_after_reage(self):
        """The whole point: age must reach W, or the late windows collapse."""
        s = AdversarialScenario(_toy_graph(), {"round_window": 7, "seed": 3})
        s.round_num = 2
        from benchmark_matrix import _apply_reage
        _apply_reage(s)
        age = s._age()
        train = s.train_mask
        ages = np.unique(age[train])
        self.assertLessEqual(int(ages.max()), 7,
                             "age must never exceed W (it indexes a window)")
        self.assertGreaterEqual(int(ages.max()), 6,
                                "age must REACH W, else windows are unused")

    def test_explicit_override_still_honoured(self):
        s = AdversarialScenario(_toy_graph(),
                                {"round_window": 7, "augment_round_split": 3})
        self.assertEqual(s.augment_round_split, 3)


class TestRetentionMetric(unittest.TestCase):
    """RT-f1_0_end is the last retention value, not a mean of 2N."""

    def _trials(self):
        # round-0 retention 10, then 60 and 80 after two rounds.
        # Correct r0_end = 80. The old double-count gave mean(10,60,80)=50.
        return [{"round0": {"f1_initial": 40.0, "f1_round0_nodes": 10.0},
                 "rounds": [
                     {"round": 1, "f1_query": 50.0, "recall_query": 60.0,
                      "f1_round0_nodes": 60.0},
                     {"round": 2, "f1_query": 70.0, "recall_query": 80.0,
                      "f1_round0_nodes": 80.0}]}]

    def test_end_is_the_last_value(self):
        from compare_tpne import rt_metrics
        m = rt_metrics(self._trials())
        self.assertAlmostEqual(m["RT-f1_0_end"], 80.0)

    def test_no_double_counting(self):
        from compare_tpne import rt_metrics
        m = rt_metrics(self._trials())
        self.assertNotAlmostEqual(m["RT-f1_0_end"], 50.0,
                                  msg="mean(10,60,80) is the double-counted bug")

    def test_gap_is_end_minus_start(self):
        from compare_tpne import rt_metrics
        m = rt_metrics(self._trials())
        self.assertAlmostEqual(m["RT-f1_0_gap"],
                               m["RT-f1_0_end"] - m["RT-f1_0_start"])

    def test_recall_is_a_mean_over_trials_not_a_single_take(self):
        """It used to be final_recall[-1]: the last trial's last round only."""
        from compare_tpne import rt_metrics
        t = [{"round0": {"f1_initial": 1.0},
              "rounds": [{"round": 1, "f1_query": 1.0, "recall_query": r,
                          "f1_round0_nodes": 1.0}]}
             for r in (10.0, 90.0)]
        m = rt_metrics(t)
        self.assertAlmostEqual(m["RT-recall_0"], 50.0)

    def test_std_is_reported(self):
        from compare_tpne import rt_metrics
        m = rt_metrics(self._trials())
        for key in ("RT-f1_0_start_std", "RT-avg_f1_t>0_std",
                    "RT-recall_0_std", "n_trials"):
            self.assertIn(key, m)


class TestTupleUnpack(unittest.TestCase):
    """next_round() returns (query, support); both must be unpacked."""

    def test_returns_two_arrays(self):
        s = AdversarialScenario(_toy_graph(), {"seed": 1})
        out = s.next_round()
        self.assertIsInstance(out, tuple)
        self.assertEqual(len(out), 2)
        for part in out:
            self.assertIsInstance(part, np.ndarray)

    def test_compare_tpne_unpacks_it(self):
        """Guard the specific call site that forgot."""
        src = (ROOT / "scripts" / "benchmark" / "core" / "compare_tpne.py").read_text()
        self.assertNotIn("query = scenario.next_round()", src,
                         "compare_tpne must unpack next_round()")

    def test_mark_predicted_rejects_a_tuple_silently(self):
        """mark_predicted on a tuple must not quietly do nothing."""
        s = AdversarialScenario(_toy_graph(), {"seed": 1})
        q, sup = s.next_round()
        before = s.predicted.copy()
        s.mark_predicted(np.asarray(q), np.ones(len(q), dtype=bool))
        self.assertTrue(s.predicted[q].all())
        # the guard exists so a future regression is loud, not silent
        with self.assertRaises((ValueError, TypeError, IndexError)):
            s.mark_predicted(q, (np.ones(len(q), dtype=bool), np.zeros(1)))


class TestAdaptiveWeights(unittest.TestCase):
    """AMDL weights must be re-derivable from the round's validation split."""

    def _ens(self):
        from backend.core.detection.detector import ThreeModelEnsemble
        rng = np.random.default_rng(0)
        cfg = {"seed": 1, "min_fit_labels": 10, "buffer_max_labels": 10000,
               "retrain_interval_events": 10 ** 9,
               "retrain_interval_seconds": 10 ** 9}
        e = ThreeModelEnsemble("t", ["a", "b", "c", "d"], cfg)
        X = rng.random((200, 4))
        y = (X[:, 0] + 0.3 * rng.random(200) > 0.7).astype(int)
        for row, lab in zip(X, y):
            e.add_labeled(row, int(lab))
        e.fit()
        return e, X, y

    def test_set_weights_from_validation_returns_weights(self):
        e, X, y = self._ens()
        w = e.set_weights_from_validation(X[:100], y[:100])
        self.assertIsNotNone(w)
        self.assertEqual(set(w), set(e and
                                     ("XGBoost", "HistGradientBoosting",
                                      "ExtraTrees")))
        self.assertAlmostEqual(sum(w.values()), 1.0, places=6)

    def test_degenerate_split_is_refused_not_guessed(self):
        """A single-class val split must not install weights."""
        e, X, y = self._ens()
        before = dict(e._weights or {})
        self.assertIsNone(e.set_weights_from_validation(X[:50],
                                                        np.zeros(50, dtype=int)))
        self.assertEqual(e._weights, before)

    def test_empty_split_is_refused(self):
        e, X, y = self._ens()
        self.assertIsNone(e.set_weights_from_validation(
            np.zeros((0, 4)), np.zeros(0, dtype=int)))


class TestMetricCompleteness(unittest.TestCase):
    """Precision and AUC must accompany recall in every record."""

    def test_safe_auc_handles_single_class(self):
        from upgraded_tpne import _safe_auc_recall
        self.assertIsNone(_safe_auc_recall(np.zeros(10, dtype=int),
                                           np.random.random(10)))

    def test_safe_auc_computes_when_both_present(self):
        from upgraded_tpne import _safe_auc_recall
        y = np.array([0, 0, 1, 1])
        self.assertAlmostEqual(_safe_auc_recall(y, np.array([.1, .2, .8, .9])),
                               1.0)

    def test_benchmark_matrix_emits_precision_and_auc(self):
        src = (ROOT / "scripts" / "benchmark" / "ablation" / "benchmark_matrix.py").read_text()
        for key in ("precision_query", "auc_query", "recall_at_p30",
                    "recall_at_p50", '"precision"', '"auc"'):
            self.assertIn(key, src,
                          f"{key} must be emitted; recall alone is "
                          f"unfalsifiable")


class TestProtocolDefaults(unittest.TestCase):
    """Defaults that must match the reference schedule."""

    def test_embedder_defaults_to_the_reference_encoder(self):
        src = (ROOT / "scripts" / "benchmark" / "core" / "upgraded_tpne.py").read_text()
        self.assertIn('ap.add_argument("--embedder", default="author"', src)

    def test_reference_epoch_budget_is_the_default(self):
        src = (ROOT / "scripts" / "benchmark" / "core" / "upgraded_tpne.py").read_text()
        self.assertIn('"--pretrain-epochs", type=int, default=500', src)
        self.assertIn('"--pretrain-epochs-round", type=int, default=300', src)
        self.assertIn('"--patience", type=int, default=75', src)

    def test_scenario_default_is_replay_not_relative(self):
        """`relative` was a 6.1x defect; nothing may silently reintroduce it."""
        src = (ROOT / "scripts" / "benchmark" / "core" / "compare_tpne.py").read_text()
        self.assertNotIn('"adver_mod": "relative"', src)
        self.assertEqual(AdversarialScenario(_toy_graph()).adver_mod, "replay")


class TestAuthorExtractor(unittest.TestCase):
    """The authors' metric extractor must group by configuration correctly.

    Two real defects lived here, both of which produced *plausible* output:

    1. ``ce_weight`` is recomputed on every round's augmented training graph
       (``supervised_multi.py:598``) and the leading ~0.0015 column is a per-row
       metric. Either one inside the grouping key splits a trial's 24 rows into
       fragments of 5/9/10, none of which contains both a round-0 start and its
       retention series -- so every fragment is skipped and the extractor
       returns *nothing at all*.
    2. ``model_name`` is the grid dimension, so in a multi-model run it varies
       *within* a trial number. A naive "constant within trial" filter deletes
       the one column that separates the rows.
    """

    def _frame(self, models, trials=2):
        import pandas as pd
        rows = []
        for m in models:
            for t in range(trials):
                base = {"device": "cpu", "exp_type": "ADVER", "round_num": 3,
                        "augment_round_split": 8, "model_name": m,
                        "h_feats": 64, "num_layers": 2, "round_window": 7,
                        "trial": t}
                # ce_weight drifts per round, exactly as the harness does
                for r, cw in ((0, 2.76), (1, 2.64), (2, 2.70)):
                    rows.append({**base, "ce_weight": cw,
                                 "round": f"round_{r}",
                                 "eval_type": ("test_set" if r == 0
                                               else f"round_{r}_nodes"),
                                 "f1": 0.5 + 0.01 * r,
                                 "rec": 0.4 + 0.01 * r,
                                 "prec": 0.4, "auc": 0.6})
                rows.append({**base, "ce_weight": 2.70, "round": "round_1",
                             "eval_type": "round_0_nodes", "f1": 0.60,
                             "rec": 0.5, "prec": 0.4, "auc": 0.6})
                rows.append({**base, "ce_weight": 2.70, "round": "round_2",
                             "eval_type": "round_0_nodes", "f1": 0.62,
                             "rec": 0.5, "prec": 0.4, "auc": 0.6})
        return pd.DataFrame(rows)

    def _round_metrics(self):
        sys.path.insert(0, str(ROOT / "vendor" / "author-tpne" / "scripts"))
        from extract_metrics import round_metrics
        return round_metrics

    def test_models_are_not_merged(self):
        m = self._round_metrics()(self._frame(["GCN", "GIN"]))
        self.assertFalse(m.empty,
                         "extractor returned nothing: a per-round column "
                         "leaked into the grouping key")
        self.assertEqual(len(m), 4, "2 models x 2 trials")

    def test_ce_weight_is_excluded_from_the_key(self):
        drop = ("ce_weight",)
        src = (ROOT / "vendor" / "author-tpne"
               / "scripts" / "extract_metrics.py").read_text()
        for d in drop:
            self.assertIn(f'"{d}"', src,
                          f"{d} must be excluded from the grouping key")

    def test_summarizer_reproduces_the_published_control(self):
        """The extractor must still yield the numbers we already know.

        config_author_control is a finished run whose reference metrics are
        66.56 +- 0.75 / 57.09 +- 2.33 / 27.50 +- 5.62.  If a change to the
        extractor moves these, the extractor is wrong.
        """
        path = (ROOT / "vendor" / "author-tpne" / "result"
                / "config_author_control")
        if not path.exists():
            self.skipTest("author control results not present")
        sys.path.insert(0, str(ROOT / "scripts" / "benchmark" / "reporting"))
        from summarize_table_a import summarize
        rows, _ = summarize(path)
        e = rows.get("XGB-SP")
        self.assertIsNotNone(e)
        self.assertAlmostEqual(e["RT-f1_0_start"]["mean"], 66.56, delta=0.15)
        self.assertAlmostEqual(e["RT-avg_f1_t>0"]["mean"], 57.09, delta=0.15)
        self.assertAlmostEqual(e["RT-recall_0"]["mean"], 27.50, delta=0.15)

    def test_partial_run_is_readable_without_combined_result(self):
        """main.py only concatenates per-model CSVs when the run finishes."""
        import extract_metrics
        src = (ROOT / "vendor" / "author-tpne" / "scripts"
               / "extract_metrics.py").read_text()
        self.assertIn("combined_result.csv", src)
        self.assertIn("pd.concat", src,
                      "per-model CSVs must be concatenated on the fly")


class TestGNNHead(unittest.TestCase):
    """The GNN arms must build a correctly shaped, sparse message passing head.

    Two defects lived here, both found only by running them:

    * the layer-width loop never advanced its input dimension, so layer 2
      expected 384 inputs and received 64 -- an immediate shape error;
    * the adjacency was built dense, which is 4.4 GB at the ~33k nodes the
      graph reaches by round 3, over this box's memory ceiling.
    """

    def test_subgraph_edges_are_remapped_to_local_positions(self):
        """Endpoints must index the SUBSET matrix, not the original node ids.

        Returning raw ids makes scipy reject the adjacency as out of range --
        and, worse, would wire the wrong nodes together on a larger matrix.
        """
        from benchmark_matrix import _ei
        g = _toy_graph(n=300, seed=1)
        idx = np.arange(120)
        src, dst = _ei(g, idx)
        self.assertTrue(len(src) >= 0)
        if len(src):
            self.assertLess(int(src.max()), len(idx),
                            "edge endpoints must be local positions")
            self.assertLess(int(dst.max()), len(idx))
            self.assertTrue(set(src.tolist()) <= set(range(len(idx))))

    def test_layer_widths_advance(self):
        from benchmark_matrix import GNNHead
        h = GNNHead(384, 0, hidden=64, layers=2)
        shapes = [tuple(l.weight.shape) for l in h.lins]
        self.assertEqual(shapes, [(64, 384), (64, 64)])

    def test_single_layer(self):
        from benchmark_matrix import GNNHead
        h = GNNHead(192, 0, hidden=32, layers=1)
        self.assertEqual([tuple(l.weight.shape) for l in h.lins],
                         [(32, 192)])

    def test_trains_and_predicts_with_isolated_nodes(self):
        from benchmark_matrix import GNNHead
        rng = np.random.default_rng(0)
        X = rng.random((60, 384)).astype("float32")
        y = np.array([0, 1] * 30)
        src, dst = np.array([], dtype=np.int64), np.array([], dtype=np.int64)
        h = GNNHead(384, 0, hidden=16, layers=2, epochs=4, patience=2)
        h.fit(X, y, edge_index=(src, dst))
        p = h.predict_proba(X)
        self.assertEqual(p.shape, (60,))
        self.assertTrue(np.all(np.isfinite(p)))

    def test_adjacency_is_sparse(self):
        from benchmark_matrix import GNNHead
        A = GNNHead._norm_adj(np.array([0, 1, 2]), np.array([1, 2, 0]), 5)
        self.assertTrue(A.is_sparse)
        self.assertEqual(tuple(A.shape), (5, 5))

    def test_state_dict_roundtrips_weights_and_biases(self):
        from benchmark_matrix import GNNHead
        h = GNNHead(64, 0, hidden=8, layers=2)
        sd = h.state_dict()
        self.assertIn("l1.b", sd)
        h.lins[0].weight.data.add_(1.0)
        changed = not np.allclose(h.lins[0].weight.detach().numpy(),
                                  sd["l0.w"].numpy())
        self.assertTrue(changed)
        h.load_state_dict(sd)
        self.assertTrue(np.allclose(h.lins[0].weight.detach().numpy(),
                                    sd["l0.w"].numpy()))


class TestGNNHeadIsActuallyLearning(unittest.TestCase):
    """The GNN arms must produce a usable ranking.

    The first implementation trained on *rows* and scored rows, so the model
    never saw the message-passing structure it was meant to exploit. Measured
    effect: ROC-AUC 0.42 (worse than chance), every probability above the 0.05
    threshold, recall exactly 1.000, and GCN and GAT returning byte-identical
    numbers -- which is what gave away that the head was degenerate rather than
    merely weak.

    The reference TPNE embedding itself ranks around 0.80 on this split, so a
    head that reads it cannot exceed it but must not fall below chance.
    """

    def _features(self, n=400, d=64, seed=0):
        rng = np.random.default_rng(seed)
        X = rng.normal(0, 1, (n, d))
        y = (X[:, 0] + 0.6 * X[:, 1] > 0).astype(int)
        return X.astype("float32"), y

    def test_learns_a_planted_signal(self):
        from benchmark_matrix import GNNHead
        X, y = self._features()
        tr, te = slice(0, 300), slice(300, 400)
        h = GNNHead(64, 0, hidden=32, layers=2, epochs=60, patience=20)
        h.fit(X[tr], y[tr])
        p = h.predict_proba(X[te])
        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(y[te], p)
        self.assertGreater(auc, 0.65,
                           f"AUC {auc:.3f} <= chance: the head is not learning")

    def test_probabilities_are_not_degenerate(self):
        """A collapsed head returns ~constant probabilities."""
        from benchmark_matrix import GNNHead
        X, y = self._features()
        h = GNNHead(64, 0, hidden=32, layers=2, epochs=40, patience=15)
        h.fit(X[:300], y[:300])
        p = h.predict_proba(X[300:])
        self.assertGreater(float(p.std()), 0.01,
                           "probabilities are near-constant")
        self.assertLess(float(p.max()), 1.0)

    def test_gcn_and_gat_are_distinguishable(self):
        """Identical numbers from two architectures meant the head was inert."""
        from benchmark_matrix import GNNHead
        X, y = self._features()
        out = []
        for att in (False, True):
            h = GNNHead(64, 1, hidden=32, layers=2, att=att, epochs=40,
                        patience=15)
            h.fit(X[:300], y[:300])
            out.append(h.predict_proba(X[300:]))
        self.assertFalse(np.allclose(out[0], out[1]),
                         "GCN and GAT produced identical predictions")

    def test_best_threshold_f1_helper(self):
        from benchmark_matrix import _best_threshold_f1
        y = np.array([0, 0, 1, 1])
        p = np.array([0.1, 0.2, 0.8, 0.9])
        self.assertAlmostEqual(_best_threshold_f1(y, p), 1.0)


class TestBinaryMacroMetrics(unittest.TestCase):
    """Binary and macro F1 must stay separate and aggregate per trial."""

    def _trial(self, r0_bin, r0_macro, q_bins, q_macros, final_rec):
        return {
            "round0": {"f1_initial": r0_bin, "f1_round0_nodes": r0_bin,
                       "macro_f1_initial": r0_macro,
                       "macro_f1_round0_nodes": r0_macro,
                       "recall": 0.8, "precision": 0.5, "accuracy": 0.75,
                       "auc": 0.84},
            "rounds": [
                {"round": i + 1, "f1_query": qb, "macro_f1_query": qm,
                 "recall_query": final_rec if i == 1 else 0.5,
                 "precision_query": 0.55,
                 "accuracy_query": 0.8,
                 "auc_query": 0.9,
                 "f1_round0_nodes": r0_bin + 0.01,
                 "macro_f1_round0_nodes": r0_macro + 0.01,
                 "recall_round0_nodes": 0.8,
                 "precision_round0_nodes": 0.5,
                 "accuracy_round0_nodes": 0.76,
                 "auc_round0_nodes": 0.85}
                for i, (qb, qm) in enumerate(zip(q_bins, q_macros))
            ],
        }

    def test_macro_and_binary_are_not_conflated(self):
        from compare_tpne import rt_metrics
        t = self._trial(0.55, 0.70, [0.60, 0.64], [0.73, 0.77], 0.75)
        m = rt_metrics([t])
        self.assertAlmostEqual(m["RT-f1_0_start"], 0.55)
        self.assertAlmostEqual(m["RT-macro_f1_0_start"], 0.70)
        self.assertAlmostEqual(m["RT-avg_f1_t>0"], 0.62)
        self.assertAlmostEqual(m["RT-macro_avg_f1_t>0"], 0.75)
        self.assertAlmostEqual(m["final_binary_f1"], 0.64)
        self.assertAlmostEqual(m["final_macro_f1"], 0.77)
        self.assertAlmostEqual(m["RT-recall_0"], 0.75)
        self.assertAlmostEqual(m["final_precision"], 0.55)
        self.assertAlmostEqual(m["final_accuracy"], 0.8)
        self.assertAlmostEqual(m["final_auc"], 0.9)

    def test_std_is_sample_std_over_trial_averages(self):
        from compare_tpne import rt_metrics
        t1 = self._trial(0.5, 0.6, [0.4, 0.6], [0.7, 0.9], 0.7)
        t2 = self._trial(0.7, 0.8, [0.6, 0.8], [0.8, 1.0], 0.9)
        m = rt_metrics([t1, t2])
        # per-trial on-round means are 0.5 and 0.7; sample std (ddof=1)
        self.assertAlmostEqual(m["RT-avg_f1_t>0"], 0.6)
        self.assertAlmostEqual(m["RT-avg_f1_t>0_std"],
                               np.std([0.5, 0.7], ddof=1))
        # flattening four rounds would give a larger std, so this pins the
        # "average within a trial first" aggregation.
        self.assertNotAlmostEqual(m["RT-avg_f1_t>0_std"],
                                  np.std([0.4, 0.6, 0.6, 0.8], ddof=1))


class TestPropagatedFeatures(unittest.TestCase):
    def test_shape_and_label_free_propagation(self):
        from backend.research.embedding.embedder import propagated_features
        rng = np.random.default_rng(0)
        X = rng.random((10, 4))
        ei = np.vstack([np.arange(9), np.arange(1, 10)])
        P = propagated_features(X, ei, hops=2)
        self.assertEqual(P.shape, (10, 12))
        self.assertTrue(np.all(np.isfinite(P)))
        P0 = propagated_features(X, ei, hops=0)
        self.assertEqual(P0.shape, (10, 4))
        np.testing.assert_allclose(P[:, :4], P0)

    def test_no_labels_or_targets_argument(self):
        """The view must be computable from features and edges alone."""
        import inspect
        from backend.research.embedding.embedder import propagated_features
        params = set(inspect.signature(propagated_features).parameters)
        self.assertEqual(params, {"features", "edge_index", "hops",
                                  "normalize", "eps"})


class TestThresholdMetric(unittest.TestCase):
    def _head(self, p):
        class _Head:
            def predict_proba(self, X):
                return np.asarray(p)
        return _Head()

    def test_binary_and_macro_select_different_thresholds(self):
        from upgraded_tpne import tune_threshold
        y = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1])
        p = np.array([0.62, 0.38, 1.0, 0.98, 0.69, 0.65, 0.69, 0.39,
                      0.14, 0.72, 0.53, 0.31])
        head = self._head(p)
        X = np.zeros((len(y), 1))
        self.assertAlmostEqual(
            tune_threshold(head, X, y, metric="binary"), 0.15)
        self.assertAlmostEqual(
            tune_threshold(head, X, y, metric="macro"), 0.70)


if __name__ == "__main__":
    unittest.main()
