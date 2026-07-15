"""
dynamics/cw.py
==============
Clohessy-Wiltshire (Hill's) relative orbital dynamics.

Describes the motion of a chaser/inspector spacecraft RELATIVE to a target that
sits at the origin of the target's Local-Vertical-Local-Horizontal (LVLH) frame:

    x  -> radial      (R-bar, points from Earth-center outward through target)
    y  -> along-track (V-bar, points along the target's velocity)
    z  -> cross-track (out of orbital plane)

The CW equations (linearised, circular reference orbit, mean motion n) are:

    x'' - 2 n y' - 3 n^2 x = ax
    y'' + 2 n x'           = ay
    z''         + n^2 z    = az

The couplings (the 2 n y' and 2 n x' terms) are the Coriolis effect that makes
relative motion CURVE — a straight-line approach is not a natural trajectory.
We propagate with the exact closed-form CW state-transition matrix (no numerical
integration error), and apply maneuvers as instantaneous delta-v changes to
velocity.
"""

import numpy as np

MU_EARTH = 3.986004418e14   # m^3/s^2

def mean_motion(altitude_km):
    """Orbital mean motion n = sqrt(mu / a^3) for a circular orbit."""
    a = 6_371_000.0 + altitude_km * 1e3
    return np.sqrt(MU_EARTH / a**3)

def cw_stm(n, t):
    """
    Closed-form CW state-transition matrix Phi(t) mapping
    state [x,y,z, vx,vy,vz] at 0 -> state at t.  6x6.
    """
    s, c = np.sin(n*t), np.cos(n*t)
    Phi = np.zeros((6, 6))
    # position from position
    Phi[0,0] = 4 - 3*c
    Phi[1,0] = 6*(s - n*t)
    Phi[1,1] = 1
    Phi[2,2] = c
    # position from velocity
    Phi[0,3] = s/n
    Phi[0,4] = 2*(1 - c)/n
    Phi[1,3] = -2*(1 - c)/n
    Phi[1,4] = (4*s - 3*n*t)/n
    Phi[2,5] = s/n
    # velocity from position
    Phi[3,0] = 3*n*s
    Phi[4,0] = 6*n*(c - 1)
    Phi[5,2] = -n*s
    # velocity from velocity
    Phi[3,3] = c
    Phi[3,4] = 2*s
    Phi[4,3] = -2*s
    Phi[4,4] = 4*c - 3
    Phi[5,5] = c
    return Phi

def propagate(state0, n, t):
    """Propagate a 6-state under free CW motion for time t."""
    return cw_stm(n, t) @ state0

def propagate_series(state0, n, times):
    """Propagate to each time in `times` (from the SAME start). Returns Nx6."""
    return np.array([cw_stm(n, t) @ state0 for t in times])
