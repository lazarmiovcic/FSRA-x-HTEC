"""Compare torque allocation in the TUMFTM solver on a synthetic oval."""

import argparse
from pathlib import Path

import numpy as np

from laptimesim.src.car_electric import CarElectric
from laptimesim.src.driver import Driver
from laptimesim.src.lap import Lap
from laptimesim.src.torque_vectoring import MODES


ROOT = Path(__file__).resolve().parent
LABELS = {"fixed": "Fixed split", "neutral": "Adaptive, zero drive yaw", "adaptive": "Adaptive with drive yaw"}


class DemoOval:
    """Uniform arc-length samples of two straights and two semicircles."""

    def __init__(self):
        straight = 72.0
        arc = 40.0
        radius = arc / np.pi
        self.stepsize = 1.0
        self.dists_cl = np.arange(0.0, 2.0 * (straight + arc) + self.stepsize, self.stepsize)
        distance = self.dists_cl[:-1]
        self.no_points = len(distance)
        self.no_points_cl = len(self.dists_cl)
        self.pars_track = {"use_pit": False, "trackname": "Probna staza"}
        self.vel_lim = np.full(self.no_points, np.inf)
        self.mu = np.ones(self.no_points)
        self.drs = np.zeros(self.no_points, dtype=bool)
        self.kappa = np.zeros(self.no_points)
        self.raceline = np.zeros((self.no_points, 2))

        right_arc = (distance >= straight) & (distance < straight + arc)
        top = (distance >= straight + arc) & (distance < 2 * straight + arc)
        left_arc = distance >= 2 * straight + arc
        self.raceline[distance < straight, 0] = distance[distance < straight]
        angle = (distance[right_arc] - straight) / radius
        self.raceline[right_arc] = np.column_stack((straight + radius * np.sin(angle), radius * (1 - np.cos(angle))))
        self.raceline[top, 0] = 2 * straight + arc - distance[top]
        self.raceline[top, 1] = 2 * radius
        angle = (distance[left_arc] - 2 * straight - arc) / radius
        self.raceline[left_arc] = np.column_stack((-radius * np.sin(angle), radius * (1 + np.cos(angle))))
        self.kappa[right_arc | left_arc] = 1.0 / radius


def simulate(mode, track=None, mass=None, find_v_start=True, power_limit=None):
    if track is None:
        track = DemoOval()
    car = CarElectric(str(ROOT / "laptimesim/input/vehicles/FS_Electric.ini"), mass=mass)
    if power_limit is not None:
        car.pars_engine["battery_power_max"] = power_limit
    start_speed = min(10.0, car.v_max_cornering(track.kappa[0], track.mu[0]))
    driver = Driver(car, {
        "em_strategy": "FCFB", "use_lift_coast": False, "use_recuperation": False,
        "yellow_s1": False, "yellow_s2": False, "yellow_s3": False,
        "initial_energy": 5e6, "vel_subtr_corner": 0.5,
    }, track, track.stepsize)
    lap = Lap(driver, track, {
        "series": "FE", "limit_braking_weak_side": "FA", "v_start": start_speed,
        "find_v_start": find_v_start, "torque_vectoring": mode,
    }, {"use_print": False})
    lap.simulate_lap()
    return lap


def export_telemetry(path, lap):
    track = lap.trackobj
    power = lap.driverobj.carobj.power_demand_e_motor_drive(lap.n_cl[:-1], lap.m_e_motor)
    np.savetxt(path, np.column_stack((lap.t_cl[:-1], track.dists_cl[:-1], track.raceline,
                                     lap.vel_cl[:-1], lap.wheel_motor_torques, power)), delimiter=",",
               header="time_s,distance_m,x_m,y_m,speed_m_s,motor_fl_nm,motor_fr_nm,motor_rl_nm,motor_rr_nm,pack_w",
               comments="", fmt="%.6f")


def save_animation(path, laps):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    fig, axes = plt.subplots(1, 1 + len(laps), figsize=(4.5 + 2.2 * len(laps), 3.6),
                             gridspec_kw={"width_ratios": [2.6] + [1] * len(laps)}, layout="constrained")
    track = next(iter(laps.values())).trackobj
    path_xy = track.raceline
    closed_path = np.vstack((path_xy, path_xy[0]))
    axes[0].plot(*closed_path.T, color="0.75", linewidth=4)
    axes[0].set(aspect="equal", xlabel="x [m]", ylabel="y [m]", title=f"FS Electric · {track.pars_track['trackname']}")
    artists = []
    for axis, (mode, lap), color in zip(axes[1:], laps.items(), ("#0072B2", "#009E73", "#D55E00")):
        marker, = axes[0].plot([], [], "o", color=color, label=LABELS[mode])
        bars = axis.bar(["FL", "FR", "RL", "RR"], [0.0] * 4, color=color)
        axis.set(title=mode, ylim=(0, lap.driverobj.carobj.pars_engine["torque_per_motor_max"] * 1.07),
                 ylabel="Motor torque [Nm]")
        artists.append((marker, bars, lap))
    axes[0].legend(loc="best", fontsize="small")

    def update(time):
        for marker, bars, lap in artists:
            x = np.interp(time, lap.t_cl, closed_path[:, 0])
            y = np.interp(time, lap.t_cl, closed_path[:, 1])
            marker.set_data([x], [y])
            index = np.searchsorted(lap.t_cl, time, side="right") - 1
            torques = lap.wheel_motor_torques[index] if time < lap.t_cl[-1] else np.zeros(4)
            for bar, torque in zip(bars, torques):
                bar.set_height(torque)
        fig.suptitle(f"Elapsed time  {time:5.2f} s")

    duration = max(lap.t_cl[-1] for lap in laps.values())
    fps = 16
    animation = FuncAnimation(fig, update, frames=np.arange(0, duration + 1 / fps, 1 / fps), cache_frame_data=False)
    animation.save(str(path), writer=PillowWriter(fps=fps), dpi=95)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, action="append", help="Repeat to select modes. Default: all three.")
    parser.add_argument("--gif", action="store_true", help="Render a 2D replay from the simulated telemetry.")
    parser.add_argument("--output", type=Path, default=ROOT / "laptimesim/output/torque_vectoring")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    laps = {}
    for mode in dict.fromkeys(args.mode or MODES):
        lap = simulate(mode)
        laps[mode] = lap
        export_telemetry(args.output / f"{mode}.csv", lap)
        print(f"{mode:>8}   {lap.t_cl[-1]:6.3f} s   {lap.e_cons_cl[-1] / 3600:7.2f} Wh")
    if args.gif:
        save_animation(args.output / "torque_vectoring_2d.gif", laps)


if __name__ == "__main__":
    main()
