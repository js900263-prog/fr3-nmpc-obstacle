"""Unit tests for causal prediction, transition handling, and input validation."""
import unittest
import numpy as np

from prediction_models import ObstaclePredictor, predictor_for_method


class PredictionModelTests(unittest.TestCase):
    def test_first_ca_observation_has_zero_acceleration(self):
        predictor = ObstaclePredictor("constant_acceleration", max_predicted_speed_mps=2.0)
        result = predictor.predict([0, 0, 0], [1, 0, 0], 0.0, 0.1, 3)
        np.testing.assert_allclose(result.estimated_acceleration, 0.0)
        np.testing.assert_allclose(result.positions[:, 0], [0, .1, .2, .3])

    def test_stop_and_restart_uses_past_observations_only(self):
        predictor = ObstaclePredictor("constant_acceleration", acceleration_lpf_alpha=1.0,
                                      max_acceleration_mps2=2.0)
        predictor.predict([0, 0, 0], [1, 0, 0], 0.0, .1, 2)
        stopped = predictor.predict([.1, 0, 0], [0, 0, 0], .1, .1, 2)
        self.assertLess(stopped.estimated_acceleration[0], 0)
        restarted = predictor.predict([.1, 0, 0], [1, 0, 0], .2, .1, 2)
        self.assertGreater(restarted.estimated_acceleration[0], 0)

    def test_random_acceleration_is_bounded(self):
        rng = np.random.default_rng(7)
        predictor = ObstaclePredictor("constant_acceleration", max_acceleration_mps2=.2,
                                      max_predicted_speed_mps=.3)
        velocity = np.zeros(3)
        for index in range(20):
            velocity += rng.uniform(-1, 1, 3)
            result = predictor.predict(np.zeros(3), velocity, index * .05, .05, 7)
            self.assertLessEqual(np.linalg.norm(result.estimated_acceleration), .2000001)
            self.assertLessEqual(np.max(np.linalg.norm(result.velocities, axis=1)), .3000001)

    def test_non_oracle_interface_has_no_ground_truth_dependency(self):
        predictor = predictor_for_method("constant_velocity")
        result = predictor.predict([1, 2, 3], [.1, 0, 0], 0, .1, 2)
        np.testing.assert_allclose(result.positions[-1], [1.02, 2, 3])
        self.assertTrue(predictor.settings()["causal"])

    def test_oracle_is_explicit_and_shape_checked(self):
        predictor = ObstaclePredictor("oracle")
        with self.assertRaises(ValueError):
            predictor.predict(np.zeros(3), np.zeros(3), 0, .1, 2)

    def test_invalid_shape_and_nonfinite_rejected(self):
        predictor = ObstaclePredictor("constant_velocity")
        with self.assertRaises(ValueError):
            predictor.predict([0, 0], [0, 0, 0], 0, .1, 2)
        with self.assertRaises(ValueError):
            predictor.predict([np.nan, 0, 0], [0, 0, 0], 0, .1, 2)


if __name__ == "__main__":
    unittest.main()
