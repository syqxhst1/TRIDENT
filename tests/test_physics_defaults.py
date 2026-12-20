"""Small CPU-only tests; run with python -m unittest discover -s tests."""
import inspect
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from tridentlib import engine


class RatioTests(unittest.TestCase):
    def test_darcy_uses_field_rms_not_source_plus_field_rms(self):
        dataset = SimpleNamespace(
            pde="darcy2d", grid_shape=(5, 5), N=1,
            U=np.full((1, 25), 4.0), aux={"a": np.ones((1, 25, 1)), "f": 1.0},
        )
        valid, ratio = engine.residual_validity(dataset)
        self.assertAlmostEqual(ratio, 0.25)
        self.assertFalse(valid)

    def test_median_is_over_first_200_or_all_available_training_fields(self):
        dataset = SimpleNamespace(pde="adv1d", grid_shape=(5, 5), N=204,
                                  U=np.ones((204, 25)), aux={})
        ratios = [0.005] * 101 + [1.0] * 103
        with patch.object(engine, "_residual_np", side_effect=lambda field, pde, aux, idx, order:
                          np.array([ratios[idx]])) as compute:
            valid, ratio = engine.residual_validity(dataset)
            self.assertEqual(compute.call_count, 200)
            self.assertTrue(valid)
            self.assertAlmostEqual(ratio, 0.005)
            dataset.N = 2
            ratios[:2] = [0.0, 0.03]
            valid, ratio = engine.residual_validity(dataset)
            self.assertFalse(valid)
            self.assertAlmostEqual(ratio, 0.015)

    def test_threshold_is_inclusive_and_invalid_fields_fail_closed(self):
        with patch.object(engine, "residual_ratios", return_value=np.array([1e-2])):
            self.assertTrue(engine.residual_validity(None)[0])
        with patch.object(engine, "residual_ratios", return_value=np.array([np.nan])):
            self.assertFalse(engine.residual_validity(None)[0])
        self.assertFalse(engine.residual_validity(SimpleNamespace(pde="temp2d"))[0])

    def test_no_test_label_fallback(self):
        test = SimpleNamespace(pde="adv1d")
        for training in (None, test):
            with self.assertRaises(ValueError):
                engine.evaluate_refined(None, test, {}, 5, calib_ds=training)


class LinearDecoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(1))

    def encode(self, coords, values):
        return torch.ones(1)

    def decode(self, latent, coords):
        field = (latent * self.scale * (coords[:, 0] + 1)).view(1, -1, 1)
        return field, torch.zeros_like(field)


class GuardTests(unittest.TestCase):
    def test_deployment_and_main_text_guards_differ(self):
        model = LinearDecoder()
        coords = torch.cartesian_prod(torch.arange(5.), torch.arange(5.))
        indices = np.arange(5)
        values = np.zeros(5, dtype=np.float32)
        values[np.random.default_rng(0).choice(5, 1, replace=False)] = 1
        inputs = (model, coords, indices, values, 0, 1, "adv1d", {"dx": 1, "dt": 1}, 0)
        options = {"grid_shape": (5, 5), "return_info": True, "res_valid": True}
        guarded, info = engine.refine(*inputs, **options)
        self.assertEqual(info["n_holdout"], 1)
        self.assertFalse(info["accepted"])
        np.testing.assert_array_equal(guarded, coords[:, 0].numpy() + 1)
        unguarded, info = engine.refine(*inputs, **options, holdout=0)
        self.assertTrue(info["accepted"])
        self.assertLess(unguarded[0], guarded[0])
        self.assertIsNone(model.scale.grad)
        self.assertEqual(model.scale.item(), 1.0)
        options["res_valid"] = False
        rolled_back, info = engine.refine(*inputs, **options, holdout=0)
        np.testing.assert_array_equal(rolled_back, guarded)

    def test_refinement_defaults(self):
        for function in (engine.refine, engine.evaluate_refined):
            parameters = inspect.signature(function).parameters
            self.assertEqual(parameters["steps"].default, 5)
            self.assertEqual(parameters["lr"].default, 1e-2)
            self.assertEqual(parameters["tol"].default, 1.0)
            self.assertEqual(parameters["holdout"].default, 0.2)


if __name__ == "__main__":
    unittest.main()
