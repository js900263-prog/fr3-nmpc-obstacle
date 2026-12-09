import numpy as np

from controller.dynamic_obstacle import (
    AdaptivePreferenceParameters,
    DynamicObstacleModel,
    DynamicRiskParameters,
    calculate_adaptive_preference,
    calculate_dynamic_risk,
)


def test_prediction_and_shadow_candidate_ranges():
    model = DynamicObstacleModel(
        position0=np.array([0.5, 0.0, 0.5]),
        amplitude=np.array([0.0, 0.3, 0.0]),
        omega=np.pi / 4.0,
        phase=-np.pi / 2.0,
        mode="sinusoidal",
    )
    prediction = model.predict(0.0, 0.05, 7)
    assert prediction.positions.shape == (8, 3)
    assert prediction.velocities.shape == (8, 3)

    risk_parameters = DynamicRiskParameters(
        d_safe=0.070,
        d_influence=0.240,
    )
    risk = calculate_dynamic_risk(
        robot_position=np.array([0.5, 0.0, 0.5]),
        robot_velocity=np.zeros(3),
        obstacle_position=np.array([0.5, -0.15, 0.5]),
        obstacle_velocity=np.array([0.0, 0.20, 0.0]),
        parameters=risk_parameters,
    )
    assert risk.closing_speed > 0.0
    assert np.isfinite(risk.ttc)
    assert 0.0 <= risk.distance_risk <= 1.0
    assert 0.0 <= risk.velocity_risk <= 1.0
    assert 0.0 <= risk.ttc_risk <= 1.0

    preference_parameters = AdaptivePreferenceParameters(
        d_safe=0.070,
        d_pref_min=0.105,
        d_pref_max=0.240,
        w0=0.45,
        w_rho=0.55,
        w_cooperation_relief=0.18,
        w_min=0.15,
        w_max=1.50,
    )
    preference = calculate_adaptive_preference(
        rho_obstacle=1.0,
        eta_cooperation=0.35,
        eta_force=0.0,
        risk=risk,
        parameters=preference_parameters,
    )
    assert 0.105 <= preference.d_preferred <= 0.240
    assert 0.15 <= preference.w_preferred <= 1.50
