import unittest

import numpy as np

from benchmark_metrics import compute_run_metrics
from benchmark_scenarios import (METHODS, SCENARIOS, BenchmarkObstacle,
                                 get_method, get_scenario)
from distance_only import arm_diagnostics_np


class BenchmarkScenarioTests(unittest.TestCase):
    def setUp(self):
        self.left = np.array([0.48, -0.22, 0.56])
        self.right = np.array([0.48, 0.22, 0.56])

    def obstacle(self, name, seed=None):
        spec = get_scenario(name)
        if seed is not None:
            from dataclasses import replace
            spec = replace(spec, seed=seed)
        return BenchmarkObstacle(spec, self.left, self.right,
                                 simulation_duration_s=10.0,
                                 prediction_padding_s=1.0)

    def test_exactly_six_scenarios_and_five_methods(self):
        self.assertEqual(len(SCENARIOS), 6)
        self.assertEqual(len(METHODS), 5)

    def test_all_scenarios_return_finite_predictions(self):
        for name in SCENARIOS:
            prediction = self.obstacle(name).true_prediction(1.3, 0.05, 7)
            self.assertEqual(prediction.positions.shape, (8, 3))
            self.assertEqual(prediction.velocities.shape, (8, 3))
            self.assertTrue(np.isfinite(prediction.positions).all())
            self.assertTrue(np.isfinite(prediction.velocities).all())

    def test_current_snapshot_repeats_latest_measurement(self):
        obstacle = self.obstacle("S2_SMALL_FAST")
        pred = obstacle.predict_for_mpc(get_method("M1_CURRENT_SNAPSHOT"), 2.0, 0.05, 7)
        current, _ = obstacle.state_at(2.0)
        self.assertTrue(np.allclose(pred.positions, current))
        self.assertTrue(np.allclose(pred.velocities, 0.0))

    def test_cv_prediction_advances_linearly(self):
        obstacle = self.obstacle("S2_SMALL_FAST")
        pred = obstacle.predict_for_mpc(get_method("M2_CV_STATIC_PREF"), 1.0, 0.05, 7)
        self.assertTrue(np.allclose(np.diff(pred.positions, axis=0),
                                    pred.velocities[:-1] * 0.05))

    def test_stop_and_go_has_exact_pause(self):
        obstacle = self.obstacle("S5_STOP_AND_GO")
        _, before = obstacle.state_at(2.19)
        pause_position, pause_velocity = obstacle.state_at(3.0)
        same_position, _ = obstacle.state_at(3.69)
        _, after = obstacle.state_at(3.71)
        self.assertGreater(np.linalg.norm(before), 0.0)
        self.assertTrue(np.allclose(pause_velocity, 0.0))
        self.assertTrue(np.allclose(pause_position, same_position))
        self.assertGreater(np.linalg.norm(after), 0.0)

    def test_random_episode_is_reproducible_and_bounded(self):
        first = self.obstacle("S6_RANDOM_MONTE_CARLO", seed=77)
        second = self.obstacle("S6_RANDOM_MONTE_CARLO", seed=77)
        third = self.obstacle("S6_RANDOM_MONTE_CARLO", seed=78)
        self.assertEqual(first.episode, second.episode)
        self.assertNotEqual(first.episode, third.episode)
        self.assertGreaterEqual(first.radius_m, 0.05)
        self.assertLessEqual(first.radius_m, 0.12)
        self.assertGreaterEqual(first.initial_speed_mps, 0.065)
        self.assertLessEqual(first.initial_speed_mps, 0.25)
        self.assertLessEqual(abs(first.lateral_offset_m), 0.05)
        for time_s in np.linspace(0.0, 10.0, 101):
            p1, v1 = first.state_at(time_s)
            p2, v2 = second.state_at(time_s)
            np.testing.assert_allclose(p1, p2)
            np.testing.assert_allclose(v1, v2)
            self.assertLessEqual(np.linalg.norm(v1), 0.30 + 1.0e-12)

    def test_random_query_is_continuous_at_knots(self):
        obstacle = self.obstacle("S6_RANDOM_MONTE_CARLO", seed=100)
        for knot in (0.5, 1.0, 2.5):
            left, _ = obstacle.state_at(knot - 1.0e-8)
            right, _ = obstacle.state_at(knot)
            self.assertLess(np.linalg.norm(left - right), 1.0e-6)

    def test_horizon_risk_removes_velocity_risk_component(self):
        method = get_method("M5_HORIZON_RISK")
        self.assertGreater(method.risk_weights_m[0], 0.0)
        self.assertEqual(method.risk_weights_m[1], 0.0)
        self.assertGreater(method.risk_weights_m[2], 0.0)

    def test_surface_geometry_subtracts_combined_radii(self):
        points = np.array([[0.30, 0.0, 0.0], [0.50, 0.0, 0.0], [0.60, 0.0, 0.0]])
        diag = arm_diagnostics_np(points, np.zeros((3, 3)), np.zeros(3), np.zeros(3),
                                  0.0, dynamic=False,
                                  combined_radii=(0.12, 0.12, 0.12))
        self.assertAlmostEqual(diag[0], 0.18, places=6)

    def test_metrics_separate_safety_task_and_smoothness(self):
        arrays = {
            "time": np.array([0.0, 0.5, 1.0]),
            "distance": np.array([[[.10]*3, [.10]*3],
                                  [[.06, .10, .10], [.10]*3],
                                  [[.10]*3, [.10]*3]]),
            "diagnostics": np.zeros((3, 2, 8)),
            "target_error": np.array([[.2, .2], [.1, .1], [.01, .01]]),
            "rL": np.array([[0, 0, 0], [.1, 0, 0], [.2, 0, 0]]),
            "rR": np.array([[0, 0, 0], [0, .1, 0], [0, .2, 0]]),
            "tau": np.array([[0, 0], [1, 1], [2, 2]]),
            "fallback": np.array([False, False, False]),
        }
        arrays["diagnostics"][:, :, 2] = np.array([3.0, 1.0, 3.0])[:, None]
        result = compute_run_metrics(arrays, d_safe=.07, ttc_critical=2.0)
        self.assertAlmostEqual(result["safe_violation_ratio"], 1 / 3)
        self.assertEqual(result["collision_ratio"], 0.0)
        self.assertAlmostEqual(result["path_length_L_m"], .2)
        self.assertAlmostEqual(result["torque_delta_rms_Nm"], 1.0)


if __name__ == "__main__":
    unittest.main()
