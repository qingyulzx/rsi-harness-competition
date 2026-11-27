import math
import unittest

import numpy as np

from adaptive_policy import design_one, tail_safe
from baselines.model import Model
from baselines.train import nasa_log_score


class AdaptivePolicyTests(unittest.TestCase):
    def test_nasa_metric_preserves_exact_comparison_and_stays_finite(self):
        errors = np.array([-105.0, 3, 30, 101, 0])
        direct = math.log1p(np.expm1(np.where(errors < 0, -errors / 13, errors / 10)).sum())
        self.assertAlmostEqual(nasa_log_score(errors), direct)
        self.assertAlmostEqual(nasa_log_score(np.array([20000.])), 2000.)
        self.assertEqual(nasa_log_score(np.array([])), 0.)

    def test_tail_guard_rejects_materially_worse_nasa_at_better_rmse(self):
        measurement = {"before": {"rmse": 56, "log1p_nasa": math.log(1000)},
                       "after": {"rmse": 54, "log1p_nasa": math.log(1100)}}
        self.assertFalse(tail_safe("C", measurement))
        self.assertTrue(tail_safe("B", measurement))

    def test_rejects_arbitrary_actions_and_unbounded_numbers(self):
        valid = {"epochs": 2, "lr_factor": .31, "batch_size": 256,
                 "objective": {"kind": "asymmetric", "over": 1.4, "under": 1}}
        check = lambda item: design_one(item, "regression", .002, 256, [])
        self.assertEqual(check(valid)["learning_rate"], .00062)
        for invalid in ({**valid, "epochs": True}, {**valid, "lr_factor": float("nan")},
                        {**valid, "objective": {"kind": "baseline", "code": "extra"}},
                        {**valid, "objective": {"kind": "asymmetric", "over": 1.4, "under": 1.2}}):
            with self.assertRaises(ValueError):
                check(invalid)

    def test_weighted_loss_changes_the_real_training_update(self):
        x = np.array([[-1.], [-.5], [0.], [.5], [1.], [2.]])
        y = np.array([0., 1., 5., 2., 3., 100.])
        # Identical seeded parameters. The large residual in the normalized target is clipped only in one run.
        baseline = Model("regression", ["scale"], [], x, y, hidden=4, seed=42, batch_size=8)
        robust = Model("regression", ["scale"], [], x, y, hidden=4, seed=42, batch_size=8)
        baseline.fit(x, y, 1)
        robust.fit(x, y, 1, huber_delta=.3)
        self.assertEqual(baseline.meta["steps"], robust.meta["steps"])
        self.assertFalse(np.allclose(baseline.predict(x), robust.predict(x)))
