import unittest

import numpy as np
import pandas as pd
from numpy.testing import assert_allclose

from example import example
from preprocessing import align, continuum, transform
from search import compare, features, soil_rmse, split_soils


class Spectra(unittest.TestCase):
    def test_reverse_axis_and_align(self):
        result = align([5, 3, 1], [[10, 6, 2], [5, 3, 1]], [1, 2, 3])
        assert_allclose(result, [[2, 4, 6], [1, 2, 3]])
        with self.assertRaises(ValueError):
            align([1, 3], [[2, 6]], [1, 4])

    def test_derivatives_use_wavenumber_spacing(self):
        x = np.arange(-40, 41, 2.5)
        y = 3 * x**2 - 7 * x + 1
        # The five mirrored samples on either end are outside this polynomial test.
        for order, expected in enumerate([y, 6 * x - 7, np.full_like(x, 6)]):
            filtered = transform([y], x, f"SG{order}")[0]
            assert_allclose(filtered[5:-5], expected[5:-5], atol=1e-10)

    def test_snv_and_scatter_correction(self):
        x = np.arange(21)
        ref = np.sin(x / 4) + 2
        scans = [ref, 3 * ref + 7]
        snv = transform(scans, x, "SNV")
        assert_allclose(snv[0], snv[1])
        assert_allclose(snv.mean(axis=1), 0, atol=1e-12)
        assert_allclose(snv.std(axis=1), 1)
        assert_allclose(transform(scans, x, "MSC", reference=ref), [ref, ref])
        with self.assertRaises(ValueError):
            transform(scans, x, "MSC", reference=-ref)

    def test_detrending_removes_quadratic_projection(self):
        x = np.linspace(-1, 1, 51)
        y = x**2 + 0.3 * x + np.sin(12 * x)
        residual = transform([y], x, "SG0-SNV-DT")
        assert_allclose(residual @ np.vander(x, 3), 0, atol=1e-10)

    def test_reflectance_envelope(self):
        r = np.array([0.4, 0.2, 0.6, 0.3, 0.4])
        upper = continuum(np.arange(5), r)
        assert_allclose(upper, [0.4, 0.5, 0.6, 0.5, 0.4])
        self.assertTrue(np.all(r / upper <= 1))

    def test_invalid_scans(self):
        with self.assertRaises(ValueError):
            transform([[1, 1, 1]], [1, 2, 3], "SNV")
        with self.assertRaises(ValueError):
            transform([[1, 2, 3]], [1, 2, 4], "SG1", window=3)


class Selection(unittest.TestCase):
    def test_soils_get_equal_weight(self):
        rows = pd.DataFrame({"soil_id": [1, 1, 2], "initial_ph": [4, 4, 4], "ph": [5, 5, 7]})
        self.assertAlmostEqual(soil_rmse(rows, [0, 0, 0]), np.sqrt(5))
        with self.assertRaises(ValueError):
            soil_rmse(rows, [0])

    def test_only_training_soils_define_msc(self):
        scans, rows = example(4)
        train = rows.iloc[[0, 1, 2, 10]]
        query = rows.iloc[[20, 30]]
        _, x = features(scans, train, query, "MSC")
        expected = transform(scans.iloc[2:], scans.columns, "MSC", reference=scans.iloc[:2].mean())
        assert_allclose(x.iloc[:, :-2], expected[:, ::10])
        assert_allclose(x.iloc[:, -2:], query[["initial_ph", "volume_ml"]])

    def test_holdout_changes_do_not_affect_selection(self):
        scans, rows = example(25)
        dev, test = split_soils(rows)
        self.assertTrue(set(dev.soil_id).isdisjoint(test.soil_id))
        before = compare(scans, dev, models=("PLS-2",))
        scans.loc[test.soil_id.unique()] = np.nan
        rows.loc[test.index, "ph"] = np.nan
        after = compare(scans, split_soils(rows)[0], models=("PLS-2",))
        pd.testing.assert_frame_equal(before, after)
        folds = after.filter(regex="^fold_").to_numpy()
        assert_allclose(after.cv_rmse, np.sqrt(np.mean(folds**2, axis=1)))


if __name__ == "__main__":
    unittest.main()
