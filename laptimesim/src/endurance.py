"""Example electrothermal pack model and a QSS Endurance pack-size sweep."""

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class Pack:
    parallel: int
    series: int = 96
    cell_ah: float = 4.5
    cell_mass: float = 0.069
    cell_resistance: float = 0.012
    ambient: float = 25.0
    reserve: float = 0.10
    max_temperature: float = 55.0
    power_limit: float = 80_000.0
    current_limit: float = 500.0

    @property
    def nominal_kwh(self):
        return self.series * self.parallel * self.cell_ah * 3.6 / 1000

    @property
    def mass(self):
        return 4.0 + 1.10 * self.series * self.parallel * self.cell_mass

    def limits(self, soc, temperature):
        cell_ocv = float(np.interp(soc, [0, 0.10, 0.30, 0.80, 1], [3.0, 3.36, 3.55, 3.93, 4.18]))
        voltage = self.series * cell_ocv
        resistance = self.series / self.parallel * self.cell_resistance * (1.0 + 0.45 * (1.0 - soc))
        derate = float(np.clip((self.max_temperature - temperature) / 13.0, 0, 1))
        current = min(35.0 * self.parallel * derate, self.current_limit,
                      max(0.0, (voltage - 2.8 * self.series) / resistance), voltage / (2 * resistance))
        return min(self.power_limit, current * (voltage - current * resistance)), voltage, resistance

    def advance(self, soc, temperature, power, seconds):
        _, voltage, resistance = self.limits(soc, temperature)
        # Numerically stable low-current root of P = I * (V_oc - I R).
        current = 2 * power / (voltage + math.sqrt(max(0.0, voltage ** 2 - 4 * resistance * power)))
        soc -= current * seconds / (3600 * self.cell_ah * self.parallel)
        thermal_mass = self.series * self.parallel * self.cell_mass * 900.0
        cooling = 12.0 + 5.5 * self.parallel  # W/K, representative rather than measured
        equilibrium = self.ambient + current ** 2 * resistance / cooling
        temperature += (equilibrium - temperature) * (-math.expm1(-cooling * seconds / thermal_mass))
        return soc, temperature


def _profile(track, mass, cap, lap_runner):
    lap = lap_runner("adaptive", track, mass, power_limit=cap)
    car = lap.driverobj.carobj
    power = car.power_demand_e_motor_drive(lap.n_cl[:-1], lap.m_e_motor)
    return np.diff(lap.t_cl), np.diff(track.dists_cl), power


def _endurance(pack, track, dry_mass, target, lap_runner):
    soc, temperature, peak_temperature = 1.0, pack.ambient, pack.ambient
    time = distance = energy = peak_power = 0.0
    mass = dry_mass + pack.mass
    profiles = {}
    history = [{"km": 0.0, "soc": 100.0, "temp": temperature}]
    status = "Završen"

    while distance < target - 1e-6:
        available = pack.limits(soc, temperature)[0]
        cap = int(available / 5000) * 5000
        if cap < 5000:
            status = "Ograničenje snage ili temperature"
            break

        # Retry the lap at a lower cap if the pack cannot supply the requested profile later in the lap.
        while cap >= 5000:
            if cap not in profiles:
                profiles[cap] = _profile(track, mass, cap, lap_runner)
            durations, lengths, powers = profiles[cap]
            trial_soc, trial_temp = soc, temperature
            trial_time = trial_distance = trial_energy = trial_peak_power = 0.0
            trial_peak_temp = peak_temperature
            retry_cap = None

            for duration, segment_length, power in zip(durations, lengths, powers):
                length = min(segment_length, target - distance - trial_distance)
                duration *= length / segment_length
                available = pack.limits(trial_soc, trial_temp)[0]
                if power > available + 0.2:
                    retry_cap = min(cap - 5000, int(available / 5000) * 5000)
                    break
                next_soc, next_temp = pack.advance(trial_soc, trial_temp, power, duration)
                if next_soc < pack.reserve:
                    status = "Dostignuta rezerva SoC-a"
                    break
                trial_soc, trial_temp = next_soc, next_temp
                trial_time += duration
                trial_distance += length
                trial_energy += power * duration / 3_600_000
                trial_peak_temp = max(trial_peak_temp, trial_temp)
                trial_peak_power = max(trial_peak_power, power)
                if distance + trial_distance >= target - 1e-6:
                    break

            if retry_cap is not None:
                cap = retry_cap
                continue
            soc, temperature = trial_soc, trial_temp
            distance += trial_distance
            time += trial_time
            energy += trial_energy
            peak_temperature = trial_peak_temp
            peak_power = max(peak_power, trial_peak_power)
            history.append({"km": distance / 1000, "soc": 100 * soc, "temp": temperature})
            break
        else:
            status = "Ograničenje snage ili temperature"
        if status != "Završen":
            break

    return {
        "parallel": pack.parallel, "nominalKwh": pack.nominal_kwh, "packKg": pack.mass, "carKg": mass,
        "finished": bool(distance >= target - 1e-6), "status": status, "distanceKm": distance / 1000,
        "time": time, "energyKwh": energy, "soc": 100 * soc, "peakTemp": peak_temperature,
        "peakKw": peak_power / 1000, "history": history,
    }


def pack_sweep(track, dry_mass, distance_km, lap_runner, candidates=range(2, 10)):
    if not 180 <= dry_mass <= 330 or not 0.2 <= distance_km <= 30:
        raise ValueError("Masa bez baterije mora biti 180–330 kg, a dužina Endurance-a 0,2–30 km.")
    rows = [_endurance(Pack(parallel), track, dry_mass, 1000 * distance_km, lap_runner) for parallel in candidates]
    finishers = [row for row in rows if row["finished"]]
    return {
        "distanceKm": distance_km, "series": 96, "rows": rows,
        "lightest": min(finishers, key=lambda row: row["packKg"])["parallel"] if finishers else None,
        "fastest": min(finishers, key=lambda row: row["time"])["parallel"] if finishers else None,
    }
