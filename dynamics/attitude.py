"""
dynamics/attitude.py
====================
Torque-free rigid-body attitude dynamics for the tumbling TARGET.

A non-cooperative target usually tumbles freely. We propagate its attitude with:
  * Euler's rotational equations (torque-free):  I w' = -(w x I w)
  * quaternion kinematics:                        q' = 1/2 * Omega(w) * q

This produces realistic tumbling — including the wobble that comes from an
asymmetric inertia tensor — rather than a simple constant spin. The inspector,
by contrast, is assumed to point its camera at the target (attitude handled in
the render wiring), so only the target needs full attitude propagation here.
"""

import numpy as np
from scipy.spatial.transform import Rotation

def quat_deriv(q, w):
    """q = [x,y,z,w] (scipy order); w = body angular velocity. Returns dq/dt."""
    qx, qy, qz, qw = q
    wx, wy, wz = w
    # 1/2 * quaternion product of (0,w) with q
    dqx = 0.5 * ( qw*wx + qy*wz - qz*wy)
    dqy = 0.5 * ( qw*wy + qz*wx - qx*wz)
    dqz = 0.5 * ( qw*wz + qx*wy - qy*wx)
    dqw = 0.5 * (-qx*wx - qy*wy - qz*wz)
    return np.array([dqx, dqy, dqz, dqw])

def euler_deriv(w, I):
    """Torque-free Euler eqn: w' = -I^-1 (w x I w). I = diag inertia (3,)."""
    Iw = I * w
    return -(np.cross(w, Iw)) / I

def propagate_attitude(q0, w0, I, times):
    """
    RK4-propagate attitude over `times` (assumed uniform-ish).
    q0=[x,y,z,w], w0=body rates (rad/s), I=(Ixx,Iyy,Izz).
    Returns quats (N,4) and rates (N,3).
    """
    q = np.array(q0, float); q /= np.linalg.norm(q)
    w = np.array(w0, float)
    I = np.array(I, float)
    qs, ws = [q.copy()], [w.copy()]
    for k in range(1, len(times)):
        dt = times[k] - times[k-1]
        # RK4 on coupled (q, w)
        def deriv(qc, wc):
            return quat_deriv(qc, wc), euler_deriv(wc, I)
        k1q, k1w = deriv(q, w)
        k2q, k2w = deriv(q + 0.5*dt*k1q, w + 0.5*dt*k1w)
        k3q, k3w = deriv(q + 0.5*dt*k2q, w + 0.5*dt*k2w)
        k4q, k4w = deriv(q + dt*k3q,     w + dt*k3w)
        q = q + (dt/6)*(k1q + 2*k2q + 2*k3q + k4q)
        w = w + (dt/6)*(k1w + 2*k2w + 2*k3w + k4w)
        q /= np.linalg.norm(q)
        qs.append(q.copy()); ws.append(w.copy())
    return np.array(qs), np.array(ws)
