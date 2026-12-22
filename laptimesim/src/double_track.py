"""Time-domain planar double-track model with a driver and an active yaw controller."""

import math

import numpy as np

from laptimesim.src.raceline import CAR_WIDTH, distance_to_centerline
from laptimesim.src.torque_vectoring import commanded_drive_forces


def _angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def _project(position, points, segments, lengths_sq, cursor):
    search = cursor + np.arange(-7, 17)
    indices = search % len(points)
    local = position - points[indices]
    directions = segments[indices]
    fraction = np.clip(np.sum(local * directions, axis=1) / lengths_sq[indices], 0, 1)
    errors = local - fraction[:, None] * directions
    nearest = int(np.argmin(np.sum(errors ** 2, axis=1)))
    return int(search[nearest]), float(fraction[nearest]), float(np.linalg.norm(errors[nearest]))


def simulate_double_track(track, reference_lap, active, width, road_center, dt=0.02):
    """Integrate x, y, heading, body velocities and yaw rate with four tire contacts."""
    car = reference_lap.driverobj.carobj
    general = car.pars_general
    engine, gears = car.pars_engine, car.pars_gearbox
    mass, gravity = general["m"], general["g"]
    wheelbase = general["lf"] + general["lr"]
    inertia = mass * 0.72 ** 2
    axle = np.array([general["lf"], general["lf"], -general["lr"], -general["lr"]])
    side = 0.5 * np.array([general["sf"], -general["sf"], general["sr"], -general["sr"]])
    efficiency = gears["eta_g"] * engine["eta_e_motor"]
    power_cap = min(engine["battery_power_max"], engine["pow_e_motor"] / engine["eta_e_motor"])

    points = track.raceline
    closed = np.vstack((points, points[0]))
    segments = np.diff(closed, axis=0)
    lengths_sq = np.sum(segments ** 2, axis=1)
    if np.any(lengths_sq < 1e-9):
        raise ValueError("Dinamički model zahtijeva putanju bez duplih uzastopnih tačaka.")
    length = track.dists_cl[-1]
    target_speed = np.minimum(reference_lap.vel_cl * 0.84, 30.0)
    target_yaw_curvature = np.r_[track.kappa, track.kappa[0]]

    position = points[0].copy()
    heading = math.atan2(segments[0, 1], segments[0, 0])
    u, v, yaw_rate = target_speed[0], 0.0, target_speed[0] * track.kappa[0]
    steering = math.atan(wheelbase * track.kappa[0])
    ax_previous, ay_previous, integral = 0.0, u * yaw_rate, 0.0
    cursor, progress = 0, 0.0
    distance_error = 0.0
    error_sq, error_max, path_error_max, energy = 0.0, 0.0, 0.0, 0.0
    times, positions, headings, speeds, distances = [], [], [], [], []
    torques, powers, moments, net_moments, commands = [], [], [], [], []
    rates, references, steer_angles, slip_angles = [], [], [], []
    max_steps = int(min(160.0, 4.0 * reference_lap.t_cl[-1] + 8.0) / dt)

    for step in range(max_steps + 1):
        cursor, fraction, distance_error = _project(position, points, segments, lengths_sq, cursor)
        progress = max(progress, (cursor + fraction) * track.stepsize)
        path_error_max = max(path_error_max, distance_error)
        times.append(step * dt)
        positions.append(position.copy())
        headings.append(heading)
        speeds.append(3.6 * math.hypot(u, v))
        distances.append(min(progress, length))
        if progress >= length or distance_error > max(5.0, width) or step == max_steps:
            break

        along = (cursor + fraction) * track.stepsize % length
        lookahead = np.clip(1.7 + 0.22 * u, 2.1, 7.0)
        look_s = (along + lookahead) % length
        aim = np.array([np.interp(look_s, track.dists_cl, component) for component in closed.T])
        direction = aim - position
        bearing_error = _angle(math.atan2(direction[1], direction[0]) - heading)
        requested_steer = math.atan2(2.0 * wheelbase * math.sin(bearing_error), max(1.0, np.linalg.norm(direction)))
        requested_steer = float(np.clip(requested_steer, -0.60, 0.60))
        steering += float(np.clip(requested_steer - steering, -4.0 * dt, 4.0 * dt))
        turn_s = (along + 0.32 * lookahead) % length
        curvature = float(np.interp(turn_s, track.dists_cl, target_yaw_curvature))
        yaw_limit = 1.25 * gravity / max(u, 2.0)
        reference_yaw = float(np.clip(u * curvature, -yaw_limit, yaw_limit))
        yaw_error = reference_yaw - yaw_rate

        angle = np.array([steering, steering, 0.0, 0.0])
        cos_steer, sin_steer = np.cos(angle), np.sin(angle)
        contact_u = u - yaw_rate * side
        contact_v = v + yaw_rate * axle
        tire_u = cos_steer * contact_u + sin_steer * contact_v
        tire_v = -sin_steer * contact_u + cos_steer * contact_v
        alpha = np.arctan2(-tire_v, np.maximum(tire_u, 1.0))
        potentials = np.asarray(car.tire_force_pots(u, ax_previous, ay_previous, 1.0)).reshape(4, 3)
        peak_x, peak_y, normal_loads = potentials.T
        lateral_fraction = np.tanh(16.0 * alpha)
        tire_y = np.maximum(0.0, peak_y) * lateral_fraction
        grip_x = np.maximum(0.0, peak_x) * np.sqrt(np.maximum(0.0, 1.0 - lateral_fraction ** 2))

        drag = car.air_res(u, False) + car.roll_res(float(normal_loads.sum()))
        speed_now = float(np.interp(along, track.dists_cl, target_speed))
        preview = min(max(1.0, 0.2 * u), 4.0)
        speed_ahead = float(np.interp((along + preview) % length, track.dists_cl, target_speed))
        speed_gradient = (speed_ahead ** 2 - speed_now ** 2) / (2 * preview)
        requested_force = mass * (2.0 * (speed_now - u) + speed_gradient) + drag

        gear, _ = car.find_gear(u)
        radius = car.r_driven_tire(u)
        motor_force = engine["torque_per_motor_max"] * gears["eta_g"] / (radius * gears["i_trans"][gear])
        drive_cap = np.minimum(grip_x, motor_force)
        force_cap = power_cap * efficiency / max(0.5, float(tire_u.max()))
        drive_force = min(max(0.0, requested_force), force_cap)
        arms = axle * sin_steer - side * cos_steer
        equal = np.full(4, min(drive_force / 4, float(drive_cap.min())))
        correction = 0.0
        propulsion = equal
        if requested_force < 0.0:
            tire_x = -grip_x * min(1.0, -requested_force / max(1.0, float(grip_x.sum())))
        else:
            if active:
                threshold = engine["max_drive_yaw_moment"]
                raw_moment = 190.0 * yaw_error + 75.0 * integral
                correction = float(np.clip(raw_moment, -threshold, threshold))
                neutral_yaw = float(arms.sum() * drive_force / 4)
                propulsion = commanded_drive_forces(drive_force, neutral_yaw + correction, drive_cap, arms)
                delivered_correction = float(arms @ propulsion) - float(arms.sum() * propulsion.sum() / 4)
                if abs(raw_moment) < threshold and abs(delivered_correction - correction) < 8.0:
                    integral = float(np.clip(integral + yaw_error * dt, -0.8, 0.8))
            tire_x = propulsion

        body_x = cos_steer * tire_x - sin_steer * tire_y
        body_y = sin_steer * tire_x + cos_steer * tire_y
        ax_previous = (float(body_x.sum()) - drag) / mass
        ay_previous = float(body_y.sum()) / mass
        total_yaw = float(axle @ body_y - side @ body_x)
        drive_yaw = float(arms @ propulsion)
        power = float(np.maximum(0.0, tire_u) @ propulsion) / efficiency
        energy += power * dt / 3600
        torques.append((propulsion * radius).tolist())
        powers.append(power / 1000)
        moments.append(drive_yaw)
        net_moments.append(total_yaw)
        commands.append(correction)
        rates.append(yaw_rate)
        references.append(reference_yaw)
        steer_angles.append(steering)
        slip_angles.append(alpha.tolist())
        error_sq += yaw_error ** 2
        error_max = max(error_max, abs(yaw_error))

        u, v = max(0.0, u + (ax_previous + yaw_rate * v) * dt), v + (ay_previous - yaw_rate * u) * dt
        yaw_rate += total_yaw / inertia * dt
        heading = _angle(heading + yaw_rate * dt)
        c, s = math.cos(heading), math.sin(heading)
        position += dt * np.array([c * u - s * v, s * u + c * v])

    positions = np.asarray(positions)
    if len(times) < 2 or not np.isfinite(positions).all():
        raise RuntimeError("Dinamički model nije mogao da prati putanju.")
    finished = bool(progress >= length)
    road_offset = float(np.max(distance_to_centerline(positions, road_center)))
    return {
        "time": times, "positions": positions.tolist(), "heading": headings, "speed": speeds,
        "distance": distances, "torque": torques, "power": powers, "yaw": moments, "netYaw": net_moments,
        "yawCommand": commands, "yawInertia": inertia,
        "yawRate": rates, "yawReference": references, "steer": steer_angles, "slip": slip_angles,
        "lapTime": times[-1] if finished else None, "energy": energy, "finished": finished,
        "withinCorridor": road_offset <= (width - CAR_WIDTH) / 2, "maxRoadOffset": road_offset,
        "maxPathError": path_error_max, "rmsYawError": math.sqrt(error_sq / len(torques)), "maxYawError": error_max,
    }
