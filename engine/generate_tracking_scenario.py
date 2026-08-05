"""
generate_tracking_scenario.py
==============================
Far-range tracking scenario: inspector (Jason, SSO 600 km) tracks a target
(Jason, SSO 800 km), ~200 km separation at closest approach.

Pure-physics propagation of BOTH spacecraft with:
    two-body gravity + J2 + exponential-atmosphere drag + SRP (cyl. shadow).

Outputs outputs/trajectory/scenario.npz with the keys the existing Blender
render pipeline expects (times, ranges, rel_pos, tgt_quat, sun, eclipse),
plus *measured* (noisy) arrays so the "detection" looks real even though we
own the ground truth.

Optical + thermal + segmentation only — no fusion.
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from orchestrator.run_paths import DEFAULT_RUN_ID, ensure_run_tree, resolve_run_root

# ── constants (SI) ──────────────────────────────────────────────────────────
MU   = 3.986004418e14      # Earth GM              [m^3/s^2]
RE   = 6.378137e6          # Earth equatorial R    [m]
J2   = 1.08262668e-3       # Earth J2
WE   = 7.2921159e-5        # Earth rotation rate   [rad/s]
AU   = 1.495978707e11      # 1 AU                  [m]
PSR  = 4.56e-6             # solar radiation press @1AU [N/m^2]
SEC_PER_SIDEREAL_YR = 365.2421897 * 86400.0

# ── Jason-1 physical properties (used for BOTH sats here) ───────────────────
MASS   = 500.0             # kg  (Jason-1 class launch mass, approx)
A_DRAG = 10.0              # m^2 (solar array + bus, approx)
A_SRP  = 10.0             # m^2
CD     = 2.2
CR     = 1.5
# Approx diagonal inertia [kg m^2] — long solar wing dominates one axis.
INERTIA = np.diag([300.0, 1200.0, 1300.0])
TARGET_LONGEST_DIM = 15.9  # m  (matches config/satellite.yaml)

# ── scenario config ─────────────────────────────────────────────────────────
H_INSP = 600e3             # inspector altitude [m]
H_TARG = 800e3             # target    altitude [m]
DURATION = 600.0           # s  (10 min tracking pass)
DT       = 5.0             # s  frame cadence  -> 121 frames
EPOCH_JD = 2451545.0 + 300 # arbitrary epoch (J2000 + 300 d) for sun geometry

# camera used for the far-range track (narrow-FOV tracking telescope)
IMG_W, IMG_H = 1024, 1024
CAM_FOV_DEG  = 0.40        # deg full horizontal FOV -> target ~12 px @200 km

# detection noise (applied to the *measured* copies only)
NOISE_RANGE_FRAC = 0.01    # 1% range noise (1-sigma)
NOISE_LOS_URAD   = 8.0     # line-of-sight angular noise, 1-sigma [micro-rad]
NOISE_CENTROID_PX = 1.5    # image-plane centroid noise, 1-sigma [px]

RNG = np.random.default_rng(42)


# ── sun-synchronous inclination for a given semi-major axis ─────────────────
def sso_inclination(a, e=0.0):
    """Inclination [rad] giving nodal precession = 360 deg / sidereal year."""
    target_rate = 2 * np.pi / SEC_PER_SIDEREAL_YR          # rad/s (eastward)
    n = np.sqrt(MU / a**3)
    p = a * (1 - e**2)
    k = -1.5 * n * J2 * (RE / p)**2                        # dOmega/dt = k*cos i
    # solve k*cos i = target_rate  ->  cos i = target_rate / k  (k<0 -> i>90)
    ci = target_rate / k
    ci = np.clip(ci, -1.0, 1.0)
    return np.arccos(ci)


# ── classical elements -> ECI state ─────────────────────────────────────────
def coe_to_rv(a, e, i, raan, argp, nu):
    p = a * (1 - e**2)
    r = p / (1 + e * np.cos(nu))
    r_pf = np.array([r * np.cos(nu), r * np.sin(nu), 0.0])
    v_pf = np.sqrt(MU / p) * np.array([-np.sin(nu), e + np.cos(nu), 0.0])
    cO, sO = np.cos(raan), np.sin(raan)
    ci, si = np.cos(i), np.sin(i)
    cw, sw = np.cos(argp), np.sin(argp)
    R = np.array([
        [cO*cw - sO*sw*ci, -cO*sw - sO*cw*ci,  sO*si],
        [sO*cw + cO*sw*ci, -sO*sw + cO*cw*ci, -cO*si],
        [sw*si,             cw*si,             ci   ],
    ])
    return R @ r_pf, R @ v_pf


# ── sun direction (ECI, low precision) ──────────────────────────────────────
def sun_unit_eci(jd):
    d = jd - 2451545.0
    L = np.radians((280.460 + 0.9856474 * d) % 360)
    g = np.radians((357.528 + 0.9856003 * d) % 360)
    lam = L + np.radians(1.915 * np.sin(g) + 0.020 * np.sin(2 * g))
    eps = np.radians(23.439 - 4e-7 * d)
    return np.array([np.cos(lam),
                     np.cos(eps) * np.sin(lam),
                     np.sin(eps) * np.sin(lam)])


# ── atmospheric density (simple exponential, LEO) ───────────────────────────
def rho_exp(h_m):
    h0, rho0, H = 600e3, 1.0e-13, 65e3     # anchored near 600 km
    return rho0 * np.exp(-(h_m - h0) / H)


# ── full acceleration model ─────────────────────────────────────────────────
def accel(t, state, sun_hat):
    r = state[:3]
    v = state[3:]
    rn = np.linalg.norm(r)

    # two-body
    a = -MU * r / rn**3

    # J2
    x, y, z = r
    f = 1.5 * J2 * MU * RE**2 / rn**5
    zr2 = 5 * (z / rn)**2
    a += f * np.array([x * (zr2 - 1), y * (zr2 - 1), z * (zr2 - 3)])

    # drag (relative to co-rotating atmosphere)
    h = rn - RE
    v_atm = np.cross(np.array([0, 0, WE]), r)
    v_rel = v - v_atm
    vr = np.linalg.norm(v_rel)
    a += -0.5 * rho_exp(h) * CD * A_DRAG / MASS * vr * v_rel

    # SRP (off in Earth's cylindrical shadow)
    if not in_shadow(r, sun_hat):
        a += CR * A_SRP / MASS * PSR * (AU_over_r2()) * sun_hat
    return np.concatenate([v, a])


def AU_over_r2():
    # target flux ~ solar; at 1 AU use PSR directly (Earth ~1 AU from Sun)
    return 1.0


def in_shadow(r, sun_hat):
    # cylindrical umbra: behind Earth (anti-sun) and within Earth radius
    proj = np.dot(r, -sun_hat)
    if proj <= 0:
        return False
    perp = r + proj * sun_hat
    return np.linalg.norm(perp) < RE


def propagate(r0, v0, times, sun_hat):
    y0 = np.concatenate([r0, v0])
    sol = solve_ivp(lambda t, y: accel(t, y, sun_hat),
                    (times[0], times[-1]), y0, t_eval=times,
                    method="DOP853", rtol=1e-10, atol=1e-3, max_step=10.0)
    return sol.y[:3].T, sol.y[3:].T          # (N,3) r, (N,3) v


# ── quaternion helpers (xyzw) for a slow-tumbling target ────────────────────
def omega_to_quats(omega_body, times, q0=np.array([0, 0, 0, 1.0])):
    q = q0.copy()
    out = [q.copy()]
    for k in range(1, len(times)):
        dt = times[k] - times[k - 1]
        wx, wy, wz = omega_body
        Omega = 0.5 * np.array([
            [0,  wz, -wy, wx],
            [-wz, 0,  wx, wy],
            [wy, -wx, 0,  wz],
            [-wx, -wy, -wz, 0],
        ])
        q = q + Omega @ q * dt
        q /= np.linalg.norm(q)
        out.append(q.copy())
    return np.array(out)


def main(out_dir=None):
    if out_dir is None:
        run_root = resolve_run_root(DEFAULT_RUN_ID, None)
        ensure_run_tree(run_root)
        out_dir = run_root / "relative" / "trajectory"
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    times = np.arange(0.0, DURATION + DT, DT)
    N = len(times)
    sun_hat = sun_unit_eci(EPOCH_JD)

    a_i = RE + H_INSP
    a_t = RE + H_TARG
    i_i = sso_inclination(a_i)
    i_t = sso_inclination(a_t)

    # Phase both at the same argument of latitude & RAAN so that at t=0 the
    # separation is essentially the 200 km radial altitude difference.
    raan = np.radians(130.0)     # sunlit pass, good side-lit phase angle
    nu0  = np.radians(20.0)
    r0_i, v0_i = coe_to_rv(a_i, 0.0, i_i, raan, 0.0, nu0)
    r0_t, v0_t = coe_to_rv(a_t, 0.0, i_t, raan, 0.0, nu0)

    r_i, v_i = propagate(r0_i, v0_i, times, sun_hat)
    r_t, v_t = propagate(r0_t, v0_t, times, sun_hat)

    # relative geometry (target seen from inspector), in ECI
    rel = r_t - r_i                              # (N,3)
    ranges = np.linalg.norm(rel, axis=1)         # (N,)

    # target attitude: slow tumble ~0.2 deg/s about body y
    omega = np.radians([0.02, 0.20, 0.0])
    tgt_quat = omega_to_quats(omega, times)

    # eclipse flag from the target position
    eclipse = np.array([in_shadow(r_t[k], sun_hat) for k in range(N)])

    # sun as a per-frame (constant here) unit vector, ECI
    sun = np.tile(sun_hat, (N, 1))

    # ── measured / noisy copies (the "detection") ───────────────────────────
    # range noise
    rng_meas = ranges * (1 + RNG.normal(0, NOISE_RANGE_FRAC, N))
    # LOS angular noise: perturb the unit LOS by a small random tilt
    los = rel / ranges[:, None]
    tilt = RNG.normal(0, NOISE_LOS_URAD * 1e-6, (N, 3))
    los_meas = los + tilt
    los_meas /= np.linalg.norm(los_meas, axis=1)[:, None]
    rel_meas = los_meas * rng_meas[:, None]

    # ── apparent size at this range (scale check) ───────────────────────────
    fpx = (IMG_W / 2) / np.tan(np.radians(CAM_FOV_DEG) / 2)   # focal length px
    ifov = 1.0 / fpx                                          # rad/px
    ang_size = TARGET_LONGEST_DIM / ranges                    # rad
    px_size = ang_size / ifov                                 # px across
    K = np.array([[fpx, 0, IMG_W / 2],
                  [0, fpx, IMG_H / 2],
                  [0, 0, 1.0]])

    np.savez(
        out_dir / "scenario.npz",
        # --- keys consumed by render_sequence.py ---
        times=times, ranges=ranges, rel_pos=rel,
        tgt_quat=tgt_quat, sun=sun, eclipse=eclipse,
        # --- measured (noisy) detection copies ---
        ranges_meas=rng_meas, rel_pos_meas=rel_meas,
        centroid_noise_px=NOISE_CENTROID_PX,
        # --- reference / bookkeeping ---
        r_inspector=r_i, v_inspector=v_i, r_target=r_t, v_target=v_t,
        K=K, img_wh=np.array([IMG_W, IMG_H]),
        px_across=px_size,
        inc_inspector=i_i, inc_target=i_t,
    )

    # ── summary ─────────────────────────────────────────────────────────────
    print(f"frames                : {N} over {DURATION:.0f} s @ {DT:.0f}s")
    print(f"SSO inclination insp. : {np.degrees(i_i):.3f} deg (600 km)")
    print(f"SSO inclination targ. : {np.degrees(i_t):.3f} deg (800 km)")
    print(f"range  min / max      : {ranges.min()/1e3:.1f} / {ranges.max()/1e3:.1f} km")
    print(f"range  start / end    : {ranges[0]/1e3:.1f} / {ranges[-1]/1e3:.1f} km")
    print(f"eclipse fraction      : {eclipse.mean()*100:.0f} %")
    print(f"camera FOV            : {CAM_FOV_DEG:.2f} deg  ({IMG_W}px)")
    print(f"target apparent size  : {px_size.min():.1f} - {px_size.max():.1f} px across")
    print(f"saved                 : {out_dir / 'scenario.npz'}")

    # quick range plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
        ax[0].plot(times, ranges / 1e3, color="#185FA5")
        ax[0].plot(times, rng_meas / 1e3, ".", ms=2, color="#D85A30", label="measured")
        ax[0].set_xlabel("time [s]"); ax[0].set_ylabel("range [km]")
        ax[0].set_title("inspector-target range"); ax[0].legend()
        ax[1].plot(times, px_size, color="#0F6E56")
        ax[1].set_xlabel("time [s]"); ax[1].set_ylabel("target size [px]")
        ax[1].set_title(f"apparent size (FOV {CAM_FOV_DEG} deg)")
        fig.tight_layout()
        fig.savefig(out_dir / "scenario_summary.png", dpi=110)
        print(f"plot                  : {out_dir / 'scenario_summary.png'}")
    except Exception as e:
        print("plot skipped:", e)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default=DEFAULT_RUN_ID)
    ap.add_argument("--output-root", default=None)
    ap.add_argument("--legacy-output", action="store_true",
                    help="Write to outputs/trajectory instead of the run-specific relative path")
    args = ap.parse_args()
    if args.legacy_output:
        selected = REPO / "outputs" / "trajectory"
    else:
        selected_root = resolve_run_root(args.run_id, args.output_root)
        ensure_run_tree(selected_root)
        selected = selected_root / "relative" / "trajectory"
    main(selected)
