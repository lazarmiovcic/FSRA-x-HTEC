"""Shared track preparation and 2D telemetry for the map and the standalone replay."""

import argparse
from copy import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.interpolate import CubicSpline

from demo_2d import DemoOval, save_animation, simulate
from laptimesim.src.double_track import simulate_double_track
from laptimesim.src.raceline import corridor, curvature_cost, inside_corridor, optimize_raceline


class MapTrack:
    """A closed periodic centerline sampled at uniform arc-length intervals."""

    def __init__(self, points):
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
            raise ValueError("Putanja mora da sadrži parove konačnih koordinata.")
        if not 4 <= len(points) <= 2000:
            raise ValueError("Putanja mora da ima između 4 i 2000 tačaka.")
        kept = [points[0]]
        for point in points[1:]:
            if np.linalg.norm(point - kept[-1]) >= 0.20:
                kept.append(point)
        if len(kept) > 1 and np.linalg.norm(kept[-1] - kept[0]) < 0.20:
            kept.pop()
        if len(kept) < 4 or np.linalg.matrix_rank(np.asarray(kept) - kept[0]) < 2:
            raise ValueError("Iscrtaj najmanje četiri različite tačke koje formiraju zatvoren krug.")

        closed = np.vstack((kept, kept[0]))
        chord = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))]
        spline = CubicSpline(chord, closed, bc_type="periodic")
        dense_u = np.linspace(0, chord[-1], max(1200, 12 * len(kept)))
        dense = spline(dense_u)
        arc_s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))]
        length = float(arc_s[-1])
        if length < 8.0:
            raise ValueError("Putanja je kraća od 8 m. Nacrtaj veći krug.")
        count = max(80, min(500, int(np.ceil(length / 1.5))))
        self.dists_cl = np.linspace(0.0, length, count + 1)
        sample_u = np.interp(self.dists_cl[:-1], arc_s, dense_u)
        tangent = spline(sample_u, 1)
        derivative = spline(sample_u, 2)
        tangent_norm = np.linalg.norm(tangent, axis=1)
        if np.min(tangent_norm) < 0.05:
            raise ValueError("Putanja ima nagli povratak. Pomjeri ili ukloni problematičnu tačku.")
        curvature = (tangent[:, 0] * derivative[:, 1] - tangent[:, 1] * derivative[:, 0]) / tangent_norm ** 3
        # Start at the tightest bend so the FB+ solver has a low-speed seam on a closed lap.
        start = int(np.argmax(np.abs(curvature)))
        self.raceline = np.roll(spline(sample_u), -start, axis=0)
        self.kappa = np.roll(curvature, -start)
        self.no_points = count
        self.no_points_cl = count + 1
        self.stepsize = length / count
        self.mu = np.ones(count)
        self.vel_lim = np.full(count, 32.0)
        self.drs = np.zeros(count, dtype=bool)
        self.pars_track = {"use_pit": False, "trackname": "Staza sa mape"}

    @classmethod
    def from_map(cls, coordinates):
        """Convert Leaflet [latitude, longitude] coordinates to local metres."""
        gps = np.asarray(coordinates, dtype=float)
        if gps.ndim != 2 or gps.shape[1] != 2 or not np.isfinite(gps).all():
            raise ValueError("Mapa mora da sadrži parove geografske širine i dužine.")
        if np.any(np.abs(gps) > [90.0, 180.0]):
            raise ValueError("Geografske koordinate su izvan dozvoljenog opsega.")
        lat_lon = np.radians(gps)
        lat, lon = lat_lon.T
        lon = np.unwrap(lon)
        x = (lon - lon.mean()) * np.cos(lat.mean())
        y = lat - lat.mean()
        return cls(np.column_stack((x, y)) * 6_371_000.0)


def run_lap(mode, track, mass, power_limit=None):
    if isinstance(track, DemoOval):
        return simulate(mode, track=track, mass=mass, power_limit=power_limit)

    # The middle lap has a warm-up lap before it and braking look-ahead after it.
    # This lets the FB+ backward pass cross the timing line without hitting its start boundary.
    repeated = copy(track)
    count = track.no_points
    repeated.no_points = count * 3
    repeated.no_points_cl = repeated.no_points + 1
    repeated.dists_cl = np.arange(repeated.no_points_cl) * track.stepsize
    repeated.raceline = np.tile(track.raceline, (3, 1))
    for name in ("kappa", "mu", "vel_lim", "drs"):
        setattr(repeated, name, np.tile(getattr(track, name), 3))

    solved = simulate(mode, track=repeated, mass=mass, find_v_start=False, power_limit=power_limit)
    closed = slice(count, 2 * count + 1)
    segments = slice(count, 2 * count)
    return SimpleNamespace(
        trackobj=track, driverobj=solved.driverobj,
        t_cl=solved.t_cl[closed] - solved.t_cl[count],
        e_cons_cl=solved.e_cons_cl[closed] - solved.e_cons_cl[count],
        vel_cl=solved.vel_cl[closed], n_cl=solved.n_cl[closed], gear_cl=solved.gear_cl[closed],
        m_e_motor=solved.m_e_motor[segments], wheel_motor_torques=solved.wheel_motor_torques[segments],
    )


def prepare_line(track, width, optimize):
    center = track.raceline
    left, right = corridor(center, width)
    bounds = {"center": np.vstack((center, center[0])).tolist()}
    for name, edge in (("left", left), ("right", right)):
        bounds[name] = np.vstack((edge, edge[0])).tolist()
    if not optimize:
        return track, bounds, None

    points, info = optimize_raceline(center, width, track.stepsize)
    if not np.array_equal(points, center):
        candidate = MapTrack(points)
        cost = float(np.sum(curvature_cost(candidate.raceline) ** 2))
        if cost < info["costBefore"] and inside_corridor(candidate.raceline, center, width):
            candidate.pars_track["trackname"] = track.pars_track["trackname"]
            bounds["optimized"] = np.vstack((candidate.raceline, candidate.raceline[0])).tolist()
            return candidate, bounds, dict(info, costAfter=cost, used=True)
    return track, bounds, dict(info, costAfter=info["costBefore"], used=False)


def replay_data(track, mass, model="qss", width=3.0, optimize=False):
    """Run both modes using the same car and track, and return compact browser telemetry."""
    if not 220 <= mass <= 340:
        raise ValueError("Izaberi masu između 220 i 340 kg.")
    if model not in ("qss", "dynamic"):
        raise ValueError("Izaberi QSS ili dinamički model.")
    road_center = track.raceline
    track, bounds, optimization = prepare_line(track, width, optimize)
    modes = {}
    reference = run_lap("fixed", track, mass)
    car = reference.driverobj.carobj
    gearbox = car.pars_gearbox
    for mode in ("fixed", "adaptive"):
        if model == "dynamic":
            modes[mode] = simulate_double_track(track, reference, mode == "adaptive", width, road_center)
            continue
        lap = reference if mode == "fixed" else run_lap(mode, track, mass)
        ratios = gearbox["i_trans"][lap.gear_cl[:-1] - 1]
        wheel_torque = lap.wheel_motor_torques * (gearbox["eta_g"] / ratios)[:, None]
        radius = np.array([car.r_driven_tire(v) for v in lap.vel_cl[:-1]])
        front, rear = car.pars_general["sf"], car.pars_general["sr"]
        yaw_arms = np.array([-front, front, -rear, rear]) / 2
        yaw = (wheel_torque / radius[:, None]) @ yaw_arms
        power = car.power_demand_e_motor_drive(lap.n_cl[:-1], lap.m_e_motor) / 1000
        modes[mode] = {
            "time": lap.t_cl.tolist(), "speed": (lap.vel_cl * 3.6).tolist(),
            "torque": wheel_torque.tolist(), "yaw": yaw.tolist(), "power": power.tolist(),
            "lapTime": float(lap.t_cl[-1]), "energy": float(lap.e_cons_cl[-1] / 3600),
        }
    return {
        "name": track.pars_track["trackname"], "length": float(track.dists_cl[-1]), "model": model,
        "xy": np.vstack((track.raceline, track.raceline[0])).tolist(), "distance": track.dists_cl.tolist(),
        "curvature": track.kappa.tolist(), "modes": modes, "bounds": bounds, "optimization": optimization,
        "powerLimit": car.pars_engine["battery_power_max"] / 1000,
        "torqueLimit": car.pars_engine["torque_per_motor_max"] * gearbox["eta_g"] / min(gearbox["i_trans"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", type=Path, help="CSV from the map with columns s_m;x_m;y_m;psi_rad;kappa_radpm")
    parser.add_argument("--mass", type=float, default=300)
    parser.add_argument("--output", type=Path, default=Path("laptimesim/output/torque_vectoring/map_2d.gif"))
    args = parser.parse_args()
    if args.track:
        points = np.loadtxt(args.track, delimiter=";", usecols=(1, 2), ndmin=2)
        track = MapTrack(points)
    else:
        track = DemoOval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    laps = {mode: run_lap(mode, track, args.mass) for mode in ("fixed", "adaptive")}
    save_animation(args.output, laps)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
