"""
Earth-centred circular orbit propagation for the overview scene.

This module is deliberately independent from the metre-scale relative
inspection trajectory. Positions are propagated and stored in kilometres.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from orchestrator.run_paths import DEFAULT_RUN_ID, ensure_run_tree, resolve_run_root


MU_EARTH_KM3_S2 = 398600.4418
DEFAULT_CONFIG = REPO / "config" / "overview.yaml"


def load_config(path=DEFAULT_CONFIG):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    return cfg


def _unit(v, name):
    arr = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(arr)
    if not np.isfinite(n) or n <= 0:
        raise ValueError(f"{name} must be a non-zero finite vector")
    return arr / n


def _validate_satellite(name, sat_cfg):
    altitude = float(sat_cfg["altitude_km"])
    inc = float(sat_cfg["inclination_deg"])
    if not np.isfinite(altitude) or altitude <= 0:
        raise ValueError(f"{name}.altitude_km must be positive")
    if not np.isfinite(inc) or inc < 0 or inc > 180:
        raise ValueError(f"{name}.inclination_deg must be in [0, 180]")
    for key in ("raan_deg", "initial_argument_of_latitude_deg"):
        val = float(sat_cfg.get(key, 0.0))
        if not np.isfinite(val):
            raise ValueError(f"{name}.{key} must be finite")


def validate_config(cfg):
    earth_radius = float(cfg["earth"]["radius_km"])
    duration = float(cfg["time"]["duration_s"])
    dt = float(cfg["time"]["dt_s"])
    path_samples = int(cfg["orbits"]["path_samples"])
    if earth_radius <= 0:
        raise ValueError("earth.radius_km must be positive")
    if duration <= 0 or dt <= 0:
        raise ValueError("time.duration_s and time.dt_s must be positive")
    if path_samples < 64:
        raise ValueError("orbits.path_samples must be at least 64")
    _validate_satellite("satellites.jason", cfg["satellites"]["jason"])
    _validate_satellite("satellites.inspector", cfg["satellites"]["inspector"])
    _unit(cfg["space"]["sun_direction_eci"], "space.sun_direction_eci")


def circular_state(radius_km, inclination_deg, raan_deg, arg_lat_deg):
    """Return ECI position and velocity for a circular orbit."""
    inc = math.radians(inclination_deg)
    raan = math.radians(raan_deg)
    u = math.radians(arg_lat_deg)
    cO, sO = math.cos(raan), math.sin(raan)
    ci, si = math.cos(inc), math.sin(inc)
    cu, su = math.cos(u), math.sin(u)

    r = radius_km * np.array([
        cO * cu - sO * su * ci,
        sO * cu + cO * su * ci,
        su * si,
    ], dtype=np.float64)
    n = math.sqrt(MU_EARTH_KM3_S2 / radius_km**3)
    v_mag = radius_km * n
    v = v_mag * np.array([
        -cO * su - sO * cu * ci,
        -sO * su + cO * cu * ci,
        cu * si,
    ], dtype=np.float64)
    return r, v


def propagate_circular(sat_cfg, earth_radius_km, times_s):
    altitude = float(sat_cfg["altitude_km"])
    radius = earth_radius_km + altitude
    n = math.sqrt(MU_EARTH_KM3_S2 / radius**3)
    u0 = float(sat_cfg.get("initial_argument_of_latitude_deg", 0.0))
    raan = float(sat_cfg.get("raan_deg", 0.0))
    inc = float(sat_cfg["inclination_deg"])
    positions = []
    velocities = []
    for t in times_s:
        r, v = circular_state(radius, inc, raan, u0 + math.degrees(n * float(t)))
        positions.append(r)
        velocities.append(v)
    return np.asarray(positions), np.asarray(velocities), n


def _mean_motion(radius_km):
    return math.sqrt(MU_EARTH_KM3_S2 / radius_km**3)


def _separation_at(t, jason_cfg, inspector_cfg, earth_radius_km):
    j_radius = earth_radius_km + float(jason_cfg["altitude_km"])
    i_radius = earth_radius_km + float(inspector_cfg["altitude_km"])
    j_u = float(jason_cfg.get("initial_argument_of_latitude_deg", 0.0)) + math.degrees(
        _mean_motion(j_radius) * t
    )
    i_u = float(inspector_cfg.get("initial_argument_of_latitude_deg", 0.0)) + math.degrees(
        _mean_motion(i_radius) * t
    )
    jr, _ = circular_state(j_radius, float(jason_cfg["inclination_deg"]), float(jason_cfg.get("raan_deg", 0.0)), j_u)
    ir, _ = circular_state(
        i_radius, float(inspector_cfg["inclination_deg"]), float(inspector_cfg.get("raan_deg", 0.0)), i_u
    )
    return float(np.linalg.norm(jr - ir))


def find_closest_approach(cfg, search_duration_s=None, coarse_step_s=5.0):
    """Propagate both orbits and locate the true global closest-approach instant.

    Rather than trusting hand-tuned initial_argument_of_latitude_deg constants to
    land a conjunction inside whatever window gets rendered, this actually
    propagates both orbits over several periods and searches for the minimum
    separation, coarse-to-fine.
    """
    earth_radius = float(cfg["earth"]["radius_km"])
    jason_cfg = cfg["satellites"]["jason"]
    inspector_cfg = cfg["satellites"]["inspector"]

    jason_period = 2.0 * math.pi / _mean_motion(earth_radius + float(jason_cfg["altitude_km"]))
    inspector_period = 2.0 * math.pi / _mean_motion(earth_radius + float(inspector_cfg["altitude_km"]))
    if search_duration_s is None:
        search_duration_s = 3.0 * max(jason_period, inspector_period)

    coarse_t = np.arange(0.0, search_duration_s, coarse_step_s)
    coarse_sep = np.array([_separation_at(t, jason_cfg, inspector_cfg, earth_radius) for t in coarse_t])
    best_idx = int(np.argmin(coarse_sep))
    t0 = max(0.0, coarse_t[best_idx] - coarse_step_s)
    t1 = coarse_t[best_idx] + coarse_step_s

    fine_t = np.linspace(t0, t1, 400)
    fine_sep = np.array([_separation_at(t, jason_cfg, inspector_cfg, earth_radius) for t in fine_t])
    fine_idx = int(np.argmin(fine_sep))
    return float(fine_t[fine_idx]), float(fine_sep[fine_idx])


def orbit_path(sat_cfg, earth_radius_km, samples):
    radius = earth_radius_km + float(sat_cfg["altitude_km"])
    us = np.linspace(0.0, 360.0, int(samples), endpoint=True)
    pts = [
        circular_state(
            radius,
            float(sat_cfg["inclination_deg"]),
            float(sat_cfg.get("raan_deg", 0.0)),
            float(sat_cfg.get("initial_argument_of_latitude_deg", 0.0)) + u,
        )[0]
        for u in us
    ]
    return np.asarray(pts, dtype=np.float64)


def build_overview_scenario(cfg):
    validate_config(cfg)
    earth_radius = float(cfg["earth"]["radius_km"])
    duration = float(cfg["time"]["duration_s"])
    dt = float(cfg["time"]["dt_s"])
    samples = int(cfg["orbits"]["path_samples"])

    # Propagate both orbits and search for the true closest approach instead of
    # trusting the configured phase constants to land one inside the render
    # window. The render window is then re-centred on that verified instant.
    t_closest, sep_closest = find_closest_approach(cfg)
    max_km = float(cfg["time"].get("closest_approach_max_km", 100.0))
    if sep_closest > max_km:
        raise ValueError(
            f"No conjunction under {max_km:.0f} km found within the search window; "
            f"closest propagated approach is {sep_closest:.1f} km at t={t_closest:.0f}s. "
            "Adjust satellite RAAN/phase in config/overview.yaml."
        )

    t = np.arange(0.0, duration + 0.5 * dt, dt, dtype=np.float64)
    epoch_offset = t_closest - duration / 2.0
    prop_t = t + epoch_offset

    jason, jason_v, jason_n = propagate_circular(cfg["satellites"]["jason"], earth_radius, prop_t)
    inspector, inspector_v, inspector_n = propagate_circular(
        cfg["satellites"]["inspector"], earth_radius, prop_t
    )
    sep = np.linalg.norm(jason - inspector, axis=1)
    closest_idx = int(np.argmin(sep))
    sun = _unit(cfg["space"]["sun_direction_eci"], "space.sun_direction_eci")

    scenario = {
        "t": t,
        "jason_eci_km": jason,
        "inspector_eci_km": inspector,
        "jason_vel_eci_km_s": jason_v,
        "inspector_vel_eci_km_s": inspector_v,
        "jason_orbit_path_km": orbit_path(cfg["satellites"]["jason"], earth_radius, samples),
        "inspector_orbit_path_km": orbit_path(cfg["satellites"]["inspector"], earth_radius, samples),
        "separation_km": sep,
        "closest_approach_frame": closest_idx,
        "closest_approach_time_s": float(t[closest_idx]),
        "closest_approach_distance_km": float(sep[closest_idx]),
        "sun_direction_eci": sun,
        "jason_mean_motion_rad_s": float(jason_n),
        "inspector_mean_motion_rad_s": float(inspector_n),
        "units": {
            "positions": "km",
            "velocities": "km/s",
            "time": "s",
            "angles": "deg",
            "blender_scale": "1 BU = %.3f km"
            % float(cfg["scale"]["km_per_blender_unit"]),
        },
        "orbital_parameters": {
            "earth_radius_km": earth_radius,
            "jason": dict(cfg["satellites"]["jason"]),
            "inspector": dict(cfg["satellites"]["inspector"]),
        },
    }
    _validate_shapes(scenario)
    return scenario


def _validate_shapes(scenario):
    n = len(scenario["t"])
    for key in ("jason_eci_km", "inspector_eci_km", "jason_vel_eci_km_s", "inspector_vel_eci_km_s"):
        arr = np.asarray(scenario[key])
        if arr.shape != (n, 3):
            raise ValueError(f"{key} has shape {arr.shape}; expected {(n, 3)}")
        if not np.isfinite(arr).all():
            raise ValueError(f"{key} contains non-finite values")
    sep = np.asarray(scenario["separation_km"])
    if sep.shape != (n,) or not np.isfinite(sep).all():
        raise ValueError("separation_km must be finite and match t")
    idx = int(scenario["closest_approach_frame"])
    if idx < 0 or idx >= n:
        raise ValueError("closest_approach_frame is outside the trajectory")


def write_overview_scenario(cfg, run_root):
    ensure_run_tree(run_root)
    out_path = Path(run_root) / "overview" / "trajectory" / "overview_scenario.npz"
    scenario = build_overview_scenario(cfg)
    np.savez(
        out_path,
        t=scenario["t"],
        jason_eci_km=scenario["jason_eci_km"],
        inspector_eci_km=scenario["inspector_eci_km"],
        jason_vel_eci_km_s=scenario["jason_vel_eci_km_s"],
        inspector_vel_eci_km_s=scenario["inspector_vel_eci_km_s"],
        jason_orbit_path_km=scenario["jason_orbit_path_km"],
        inspector_orbit_path_km=scenario["inspector_orbit_path_km"],
        separation_km=scenario["separation_km"],
        closest_approach_frame=np.array(scenario["closest_approach_frame"], dtype=np.int64),
        closest_approach_time_s=np.array(scenario["closest_approach_time_s"], dtype=np.float64),
        closest_approach_distance_km=np.array(
            scenario["closest_approach_distance_km"], dtype=np.float64
        ),
        sun_direction_eci=scenario["sun_direction_eci"],
        orbital_parameters_json=json.dumps(scenario["orbital_parameters"], indent=2),
        units_json=json.dumps(scenario["units"], indent=2),
        config_json=json.dumps(cfg, indent=2),
    )
    return out_path, scenario


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default=DEFAULT_RUN_ID)
    ap.add_argument("--output-root", default=None)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--validate-only", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    scenario = build_overview_scenario(cfg)
    run_root = resolve_run_root(args.run_id, args.output_root)
    print(f"[overview] run_id: {args.run_id}")
    print(f"[overview] run directory: {run_root}")
    print(f"[overview] samples: {len(scenario['t'])}")
    print(
        "[overview] closest approach: frame %d, t=%.1fs, %.3f km"
        % (
            scenario["closest_approach_frame"],
            scenario["closest_approach_time_s"],
            scenario["closest_approach_distance_km"],
        )
    )
    print(
        "[overview] Blender scale: 1 BU = %.1f km"
        % float(cfg["scale"]["km_per_blender_unit"])
    )
    if args.validate_only:
        print("[overview] validation only; no files written")
        return 0

    out_path, _ = write_overview_scenario(cfg, run_root)
    print(f"[overview] saved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
