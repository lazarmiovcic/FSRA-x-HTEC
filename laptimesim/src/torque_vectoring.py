"""Drive-force allocation for four independent motors in wheel order FL, FR, RL, RR."""

import numpy as np
from scipy.optimize import minimize


MODES = ("fixed", "neutral", "adaptive")


def commanded_drive_forces(force, moment, capacity, arms):
    """Allocate positive drive force and the closest feasible absolute yaw moment."""
    force = min(max(0.0, force), float(capacity.sum()))
    if force == 0.0:
        return np.zeros(4)

    # Start from a feasible, nearly equal split and move towards a yaw extremum as needed.
    remaining = force
    balanced = np.zeros(4)
    order = np.argsort(capacity)
    for step, i in enumerate(order):
        balanced[i] = min(capacity[i], remaining / (4 - step))
        remaining -= balanced[i]

    base_yaw = float(arms @ balanced)
    direction = np.argsort(arms if moment < base_yaw else -arms)
    extreme = np.zeros(4)
    remaining = force
    for i in direction:
        extreme[i] = min(capacity[i], max(0.0, remaining))
        remaining -= extreme[i]
    span = float(arms @ extreme) - base_yaw
    if abs(span) < 1e-9:
        return balanced
    return balanced + np.clip((moment - base_yaw) / span, 0.0, 1.0) * (extreme - balanced)


def allocate_forces(mode, peak_x, peak_y, lateral_force, axle_distances, track_widths,
                    motor_force, total_force_limit, exponent, max_yaw):
    """Maximize drive force with per-tire limits and quasi-static yaw balance.

    Loads and tire capacities are fixed for the current solver step. Positive yaw turns left.
    The neutral strategy allows unequal wheel forces with zero net drive yaw.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown torque-vectoring mode: {mode}")

    peak_x = np.maximum(np.asarray(peak_x, dtype=float), 0.0)
    peak_y = np.maximum(np.asarray(peak_y, dtype=float), 0.0)
    if total_force_limit <= 0.0 or motor_force <= 0.0:
        return np.zeros(4)

    front_distance, rear_distance = axle_distances
    wheelbase = front_distance + rear_distance
    front_peak, rear_peak = peak_y.reshape(2, 2).sum(axis=1)
    if min(front_peak, rear_peak) == 0.0:
        return np.zeros(4)

    front_width, rear_width = track_widths
    yaw_arms = 0.5 * np.array([-front_width, front_width, -rear_width, rear_width])
    front_force = lateral_force * rear_distance / wheelbase
    rear_force = lateral_force - front_force
    lateral_fraction = np.array([front_force / front_peak] * 2 + [rear_force / rear_peak] * 2)
    # Each axle shares lateral force in proportion to its tires' lateral capacities.
    yaw_effect = np.array([-1.0 / front_peak] * 2 + [1.0 / rear_peak] * 2) / wheelbase

    reserve = np.maximum(1.0 - np.abs(lateral_fraction) ** exponent, 0.0)
    tire_force = peak_x * reserve ** (1.0 / exponent)
    fixed_force = min(float(np.min(tire_force)), motor_force, total_force_limit / 4.0)
    fixed = np.full(4, fixed_force)
    if mode == "fixed" or fixed_force >= total_force_limit / 4.0:
        return fixed

    scale = max(1.0, min(total_force_limit, 4.0 * motor_force), float(np.max(peak_x)))
    yaw_per_unit = yaw_arms * scale
    total_limit = min(total_force_limit, 4.0 * motor_force) / scale
    zero_yaw = mode == "neutral" or max_yaw == 0.0 or abs(lateral_force) < 1e-9
    upper = np.minimum(tire_force if zero_yaw else peak_x, motor_force) / scale
    normalized_peak = np.where(peak_x > 0.0, peak_x / scale, 1.0)

    def grip_margin(force):
        drive_yaw = yaw_per_unit @ force
        combined_lateral = lateral_fraction + yaw_effect * drive_yaw
        return 1.0 - np.abs(force / normalized_peak) ** exponent - np.abs(combined_lateral) ** exponent

    constraints = [{"type": "ineq", "fun": lambda force: total_limit - np.sum(force)}]
    if zero_yaw:
        constraints.append({"type": "eq", "fun": lambda force: yaw_arms @ force})
    else:
        constraints.extend((
            {"type": "ineq", "fun": grip_margin},
            {"type": "ineq", "fun": lambda force: max_yaw / scale - yaw_arms @ force},
            {"type": "ineq", "fun": lambda force: max_yaw / scale + yaw_arms @ force},
        ))

    result = minimize(
        lambda force: -np.sum(force) + 1e-6 * (force @ force),
        fixed / scale,
        method="SLSQP",
        bounds=list(zip(np.zeros(4), upper)),
        constraints=constraints,
        options={"ftol": 1e-9, "maxiter": 75},
    )
    candidate = np.clip(result.x, 0.0, upper)
    if (not result.success
            or np.min(grip_margin(candidate)) < -1e-6
            or abs(yaw_arms @ candidate) > (0.0 if zero_yaw else max_yaw / scale) + 1e-7
            or candidate.sum() > total_limit + 1e-7
            or candidate.sum() < fixed.sum() / scale - 1e-7):
        return fixed
    return candidate * scale
