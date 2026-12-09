import numpy as np
import pytest

from controller.dynamic_obstacle import (
    AdaptivePreferenceParameters,
    DynamicObstacleModel,
    DynamicRiskParameters,
    calculate_adaptive_preference,
    calculate_closing_speed,
    calculate_dynamic_risk,
    calculate_ttc,
)


def test_constant_velocity_prediction():
    model = DynamicObstacleModel(
        position0=np.array([0.0, 0.0, 0.0]),
        velocity=np.array([1.0, 0.0, 0.0]),
        mode="constant_velocity",
    )

    prediction = model.predict(
        current_time_s=0.0,
        dt=0.1,
        horizon=3,
    )

    assert prediction.positions.shape == (4, 3)
    assert prediction.velocities.shape == (4, 3)

    np.testing.assert_allclose(
        prediction.positions[-1],
        np.array([0.3, 0.0, 0.0]),
        atol=1.0e-12,
    )


def test_sinusoidal_position_and_velocity():
    model = DynamicObstacleModel(
        position0=np.array([0.5, 0.0, 0.5]),
        amplitude=np.array([0.0, 0.2, 0.0]),
        omega=2.0,
        phase=0.0,
        mode="sinusoidal",
    )

    state0 = model.state_at(0.0)

    np.testing.assert_allclose(
        state0.position,
        np.array([0.5, 0.0, 0.5]),
        atol=1.0e-12,
    )

    np.testing.assert_allclose(
        state0.velocity,
        np.array([0.0, 0.4, 0.0]),
        atol=1.0e-12,
    )


def test_approaching_obstacle_has_positive_closing_speed():
    closing_speed = calculate_closing_speed(
        robot_position=np.array([0.0, 0.0, 0.0]),
        robot_velocity=np.array([0.0, 0.0, 0.0]),
        obstacle_position=np.array([1.0, 0.0, 0.0]),
        obstacle_velocity=np.array([-0.2, 0.0, 0.0]),
    )

    assert closing_speed == pytest.approx(0.2)


def test_departing_obstacle_has_zero_closing_speed():
    closing_speed = calculate_closing_speed(
        robot_position=np.array([0.0, 0.0, 0.0]),
        robot_velocity=np.array([0.0, 0.0, 0.0]),
        obstacle_position=np.array([1.0, 0.0, 0.0]),
        obstacle_velocity=np.array([0.2, 0.0, 0.0]),
    )

    assert closing_speed == pytest.approx(0.0)


def test_ttc_calculation():
    ttc = calculate_ttc(
        clearance=0.30,
        d_safe=0.07,
        closing_speed=0.20,
    )

    assert ttc == pytest.approx(1.15, abs=1.0e-6)


def test_non_approaching_ttc_is_infinite():
    ttc = calculate_ttc(
        clearance=0.30,
        d_safe=0.07,
        closing_speed=0.0,
    )

    assert np.isinf(ttc)


def test_dynamic_risk_increases_for_approaching_obstacle():
    parameters = DynamicRiskParameters(
        d_safe=0.07,
        d_influence=0.24,
        v_close_reference=0.50,
        ttc_min=0.30,
        ttc_critical=2.0,
    )

    approaching = calculate_dynamic_risk(
        robot_position=np.array([0.0, 0.0, 0.0]),
        robot_velocity=np.zeros(3),
        obstacle_position=np.array([0.20, 0.0, 0.0]),
        obstacle_velocity=np.array([-0.20, 0.0, 0.0]),
        parameters=parameters,
    )

    departing = calculate_dynamic_risk(
        robot_position=np.array([0.0, 0.0, 0.0]),
        robot_velocity=np.zeros(3),
        obstacle_position=np.array([0.20, 0.0, 0.0]),
        obstacle_velocity=np.array([0.20, 0.0, 0.0]),
        parameters=parameters,
    )

    assert approaching.velocity_risk > departing.velocity_risk
    assert approaching.ttc_risk > departing.ttc_risk


def test_dynamic_preference_is_not_smaller_than_static():
    risk_parameters = DynamicRiskParameters()

    risk = calculate_dynamic_risk(
        robot_position=np.array([0.0, 0.0, 0.0]),
        robot_velocity=np.zeros(3),
        obstacle_position=np.array([0.20, 0.0, 0.0]),
        obstacle_velocity=np.array([-0.20, 0.0, 0.0]),
        parameters=risk_parameters,
    )

    preference = calculate_adaptive_preference(
        rho_obstacle=0.6,
        eta_cooperation=0.8,
        eta_force=0.0,
        risk=risk,
        parameters=AdaptivePreferenceParameters(),
    )

    assert preference.d_preferred >= preference.d_static
    assert preference.w_preferred >= preference.w_static
