import unittest

import numpy as np

from example import example
from search import features, split_soils
from study import assess, study_grid


class ProtocolTests(unittest.TestCase):
    def test_spectral_inputs_and_grid(self):
        x, y = example(20)
        z = study_grid(x)
        self.assertEqual(z.shape, (20, 2201))
        train, test = split_soils(y)
        features_train, _ = features(z, train, test, "SNV", initial=False, step=1)
        self.assertNotIn("initial_ph", features_train)
        self.assertEqual(features_train.shape[1], 2202)

    def test_two_input_sets(self):
        x, y = example(20)
        ranks, errors = assess(x, y, models=("PLS-2",), step=40)
        self.assertEqual(len(ranks), 18)
        self.assertEqual(list(errors.inputs), ["Spectral", "Hybrid"])
        self.assertTrue(np.isfinite(errors.holdout_rmse).all())
