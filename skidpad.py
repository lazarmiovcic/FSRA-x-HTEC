"""FS Rules 2026 v1.1 D4 centerline and four-circle QSS replay."""

import numpy as np

from demo_2d import DemoOval
from live_2d_sim import replay_data


RADIUS = 9.125
WIDTH = 3.0
SAMPLES = 120


class SkidpadCircle(DemoOval):
    def __init__(self, side):
        self.no_points = SAMPLES
        self.no_points_cl = SAMPLES + 1
        self.stepsize = 2 * np.pi * RADIUS / SAMPLES
        self.dists_cl = np.arange(self.no_points_cl) * self.stepsize
        self.kappa = np.full(SAMPLES, -side / RADIUS)
        angle = -side * np.linspace(0, 2 * np.pi, SAMPLES, endpoint=False)
        self.raceline = RADIUS * np.column_stack((side * (1 - np.cos(angle)), -side * np.sin(angle)))
        self.mu = np.ones(SAMPLES)
        self.vel_lim = np.full(SAMPLES, np.inf)
        self.drs = np.zeros(SAMPLES, dtype=bool)
        self.pars_track = {"use_pit": False, "trackname": "Skidpad"}


def skidpad_replay(mass):
    right = replay_data(SkidpadCircle(1), mass, width=WIDTH)
    left = replay_data(SkidpadCircle(-1), mass, width=WIDTH)
    runs = (right, right, left, left)
    result = dict(right, name="Skidpad", geometry="skidpad", bounds=None)
    result["xy"] = [point for run in runs for point in run["xy"][:-1]] + [[0, 0]]
    result["distance"] = (np.arange(4 * SAMPLES + 1) * (2 * np.pi * RADIUS / SAMPLES)).tolist()
    result["length"] = result["distance"][-1]
    result["curvature"] = [value for run in runs for value in run["curvature"]]
    theta = np.linspace(0, 2 * np.pi, SAMPLES + 1)
    result["outlines"] = [
        np.column_stack((side * RADIUS + radius * np.cos(theta), radius * np.sin(theta))).tolist()
        for side in (1, -1) for radius in (RADIUS - WIDTH / 2, RADIUS + WIDTH / 2)
    ]
    result["modes"] = {}
    for name in ("fixed", "adaptive"):
        profiles = [run["modes"][name] for run in runs]
        time = [0.0]
        for profile in profiles:
            offset = time[-1]
            time.extend(offset + t for t in profile["time"][1:])
        data = {key: [value for profile in profiles for value in profile[key]] for key in ("torque", "yaw", "power")}
        data["speed"] = [v for profile in profiles for v in profile["speed"][:-1]] + [profiles[-1]["speed"][-1]]
        right_time, left_time = profiles[1]["lapTime"], profiles[3]["lapTime"]
        result["modes"][name] = dict(data, time=time, lapTime=(right_time + left_time) / 2,
                                     energy=sum(profile["energy"] for profile in profiles),
                                     timedRight=right_time, timedLeft=left_time)
    return result
