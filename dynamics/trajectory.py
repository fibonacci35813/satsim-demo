"""
dynamics/trajectory.py
======================
Assemble the full inspection scenario.  All tunable numbers are read from
config/orbit.yaml — do not hard-code them here.

Run standalone (no Blender) to generate + plot:
    python dynamics/trajectory.py
"""

import numpy as np
import os, sys, yaml
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dynamics.cw import mean_motion, cw_stm, propagate_series
from dynamics.attitude import propagate_attitude
from orchestrator.run_paths import DEFAULT_RUN_ID, ensure_run_tree, resolve_run_root

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------------------
def _load_orbit_cfg():
    path = os.path.join(REPO, "config", "orbit.yaml")
    with open(path) as f:
        return yaml.safe_load(f)


def two_impulse_transfer(r0, r_target, n, tof):
    """CW two-impulse rendezvous.  Returns (v_after_depart_burn, v_at_arrival)."""
    Phi = cw_stm(n, tof)
    Mrr, Mrv = Phi[:3, :3], Phi[:3, 3:]
    Mvr, Mvv = Phi[3:, :3], Phi[3:, 3:]
    v0_plus = np.linalg.solve(Mrv, r_target - Mrr @ r0)
    v_arrival = Mvr @ r0 + Mvv @ v0_plus
    return v0_plus, v_arrival


def design_vbar_approach(cfg):
    n = mean_motion(cfg["altitude_km"])
    waypoints = cfg["waypoints_m"]
    leg_time = cfg["leg_time_s"]
    dt = cfg["dt_s"]

    state = np.array([2.0, waypoints[0], 0.0, 0.0, 0.0, 0.0])
    all_t, all_r, all_v = [], [], []
    burn_times, dv_list = [], []
    t_now = 0.0

    for wp_next in waypoints[1:]:
        r0 = state[:3]
        r_target = np.array([0.0, wp_next, 0.0])
        v0_plus, _ = two_impulse_transfer(r0, r_target, n, leg_time)
        dv_list.append((v0_plus - state[3:]).copy())
        burn_times.append(t_now)
        state[3:] = v0_plus

        leg_times = np.arange(0, leg_time + 1e-9, dt)
        seg = propagate_series(state, n, leg_times)
        start_i = 0 if not all_t else 1
        for i in range(start_i, len(leg_times)):
            all_t.append(t_now + leg_times[i])
            all_r.append(seg[i, :3])
            all_v.append(seg[i, 3:])
        state = seg[-1].copy()
        state[3:] = 0.0          # null residual velocity at each waypoint
        t_now += leg_time

    return (np.array(all_t), np.array(all_r), np.array(all_v),
            np.array(burn_times), dv_list, n)


def sun_and_eclipse(times, cfg):
    """
    Sun direction in LVLH + eclipse flag per time step.
    Eclipse is defined by an orbital-phase band in config/orbit.yaml so that
    the middle third of the approach is in shadow.
    """
    n = mean_motion(cfg["altitude_km"])
    beta = np.radians(cfg["beta_deg"])
    phi0 = np.radians(cfg["start_phase_deg"])
    entry = np.radians(cfg["eclipse_entry_phase_deg"])
    exit_ = np.radians(cfg["eclipse_exit_phase_deg"])

    sun_dirs, eclipse = [], []
    for t in times:
        theta = phi0 + n * t
        s = np.array([np.cos(theta) * np.cos(beta),
                      np.sin(theta) * np.cos(beta),
                      np.sin(beta)])
        s /= np.linalg.norm(s)
        sun_dirs.append(s)

        theta_mod = theta % (2 * np.pi)
        if entry <= exit_:
            ecl = entry <= theta_mod <= exit_
        else:                          # window wraps around 2π
            ecl = theta_mod >= entry or theta_mod <= exit_
        eclipse.append(bool(ecl))

    return np.array(sun_dirs), np.array(eclipse)


def build_scenario(cfg=None):
    if cfg is None:
        cfg = _load_orbit_cfg()
    t, r, v, burn_t, dvs, n = design_vbar_approach(cfg)

    I = np.array(cfg["inertia_diag"])
    q0 = np.array([0.0, 0.0, 0.0, 1.0])
    w0 = np.radians(cfg["w0_deg_s"])
    quats, rates = propagate_attitude(q0, w0, I, t)

    sun, ecl = sun_and_eclipse(t, cfg)
    ranges = np.linalg.norm(r, axis=1)

    return dict(t=t, rel_pos=r, rel_vel=v,
                target_quat=quats, sun=sun, eclipse=ecl,
                ranges=ranges, burn_t=burn_t, dvs=dvs, n=n)


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default=DEFAULT_RUN_ID)
    ap.add_argument("--output-root", default=None)
    ap.add_argument("--legacy-output", action="store_true",
                    help="Write to outputs/trajectory instead of the run-specific relative path")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    cfg = _load_orbit_cfg()
    S = build_scenario(cfg)
    r, t = S["rel_pos"], S["t"]
    ecl = S["eclipse"]
    ecl_arr = np.array(ecl)

    if args.legacy_output:
        OUT = os.path.join(REPO, "outputs", "trajectory")
        run_root = None
    else:
        run_root = resolve_run_root(args.run_id, args.output_root)
        ensure_run_tree(run_root)
        OUT = os.path.join(run_root, "relative", "trajectory")
    os.makedirs(OUT, exist_ok=True)

    if not args.no_plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=(15, 4.6))
        fig.patch.set_facecolor("#0a0f1a")

        # 1) in-plane (CW view)
        ax1 = fig.add_subplot(131)
        ax1.set_facecolor("#0d1424")
        ax1.plot(r[:, 1], r[:, 0], color="#5ed3e0", lw=1.8)
        ax1.scatter([0], [0], c="#e8a64c", s=120, marker="*", zorder=5, label="target")
        ax1.scatter([r[0, 1]], [r[0, 0]], c="#57c88a", s=40, label="start")
        ax1.scatter([r[-1, 1]], [r[-1, 0]], c="#e0705f", s=40, label="end")
        if ecl_arr.any():
            ax1.plot(r[ecl_arr, 1], r[ecl_arr, 0], color="#4a6fa5", lw=4, alpha=0.5,
                     label="eclipse")
        ax1.set_xlabel("along-track  y  (m)")
        ax1.set_ylabel("radial  x  (m)")
        ax1.set_title("V-bar approach (CW in-plane)", color="#e7eefc", family="monospace")
        ax1.legend(fontsize=7)
        ax1.grid(alpha=0.15)
        ax1.invert_xaxis()

        # 2) range + eclipse band
        ax2 = fig.add_subplot(132)
        ax2.set_facecolor("#0d1424")
        ax2.plot(t / 60, S["ranges"], color="#5ed3e0", lw=1.8)
        for bt in S["burn_t"]:
            ax2.axvline(bt / 60, color="#e8a64c", ls="--", alpha=0.5, lw=1)
        ax2.fill_between(t / 60, 0, S["ranges"].max() * 1.05, where=ecl_arr,
                         color="#20304a", alpha=0.6, label="eclipse")
        ax2.set_xlabel("time (min)")
        ax2.set_ylabel("range to target (m)")
        ax2.set_title("range + burns + eclipse", color="#e7eefc", family="monospace")
        ax2.legend(fontsize=7)
        ax2.grid(alpha=0.15)

        # 3) 3D
        ax3 = fig.add_subplot(133, projection="3d")
        ax3.set_facecolor("#0d1424")
        ax3.plot(r[:, 1], r[:, 0], r[:, 2], color="#5ed3e0", lw=1.6)
        ax3.scatter([0], [0], [0], c="#e8a64c", s=120, marker="*")
        ax3.set_xlabel("y along-track")
        ax3.set_ylabel("x radial")
        ax3.set_zlabel("z cross-track")
        ax3.set_title("3D relative path", color="#e7eefc", family="monospace")
        for pane in (ax3.xaxis, ax3.yaxis, ax3.zaxis):
            pane.pane.set_facecolor((0.05, 0.08, 0.14, 1))

        for ax in (ax1, ax2):
            ax.tick_params(colors="#8ea1c4")
            for sp in ax.spines.values():
                sp.set_color("#243450")

        plt.tight_layout()
        plt.savefig(os.path.join(OUT, "trajectory.png"), dpi=110,
                    facecolor="#0a0f1a", bbox_inches="tight")

    np.savez(os.path.join(OUT, "scenario.npz"),
             t=S["t"], rel_pos=S["rel_pos"], rel_vel=S["rel_vel"],
             target_quat=S["target_quat"], sun=S["sun"],
             eclipse=S["eclipse"].astype(np.uint8),
             ranges=S["ranges"])

    n_ecl = int(ecl_arr.sum())
    print(f"frames: {len(t)}   duration: {t[-1]/60:.1f} min")
    print(f"range: {S['ranges'][0]:.1f} m -> {S['ranges'][-1]:.1f} m")
    print(f"burns: {len(S['burn_t'])}   total dv: "
          f"{sum(np.linalg.norm(d) for d in S['dvs']):.3f} m/s")
    print(f"eclipse frames: {n_ecl}/{len(t)}  "
          f"({100*n_ecl/len(t):.1f}%)  "
          f"[frames {int(np.where(ecl_arr)[0][0]) if n_ecl else '-'}"
          f"-{int(np.where(ecl_arr)[0][-1]) if n_ecl else '-'}]")
    if run_root is not None:
        print(f"run directory: {run_root}")
    print(f"saved -> {OUT}/scenario.npz")
