"""
engine/thermal.py
=================
Temperature model and colour mapping for the thermal-IR simulation.
Pure-Python — no Blender dependency.  Imported by validate/ and demo/.
The Blender-side material update lives in engine/scene.update_thermal().
"""

import numpy as np

T_MIN     = 175.0   # K — coldest value in the colour map
T_MAX     = 345.0   # K — hottest value
T_ECLIPSE = 200.0   # K — equilibrium temperature in eclipse

THERMAL_PARAMS = {
    1: dict(T_base=280, T_sun=30),    # body / MLI
    2: dict(T_base=270, T_sun=20),    # solar panel
    3: dict(T_base=285, T_sun=45),    # antenna / instrument (high absorptivity)
    4: dict(T_base=265, T_sun=25),    # other
}


def part_temperature(comp_index, sun_dot, is_eclipse):
    """
    Compute surface temperature (K) for a part.
    comp_index : 1=body, 2=panel, 3=antenna, 4=other
    sun_dot    : dot product of surface normal with sun direction [0,1]
    is_eclipse : bool
    """
    if is_eclipse:
        return T_ECLIPSE
    p = THERMAL_PARAMS.get(comp_index, THERMAL_PARAMS[4])
    return p["T_base"] + p["T_sun"] * max(0.0, sun_dot)


def temp_to_rgb(T):
    """
    Map temperature (K) to RGB in [0,1]^3 for false-colour TIR visualisation.
    Black-body inspired: cold=blue, warm=cyan→yellow, hot=red.
    Accepts a scalar or an ndarray.
    """
    T = np.asarray(T, dtype=float)
    t = np.clip((T - T_MIN) / (T_MAX - T_MIN), 0.0, 1.0)
    r = np.clip(2 * t - 0.5, 0.0, 1.0)
    g = np.clip(1 - np.abs(2 * t - 1), 0.0, 1.0) * 0.8
    b = np.clip(1 - 2 * t, 0.0, 1.0)
    return np.stack([r, g, b], axis=-1)


def make_thermal_image(seg_img_rgb, sun_dot_map, is_eclipse, noise_std=0.01):
    """
    Synthesise a thermal image from a segmentation image (H×W×3, uint8 0-255)
    and a per-pixel sun-dot map (H×W float32 0-1).
    Returns a float32 RGB image in [0,1].

    seg_img_rgb : rendered SEG pass decoded into component colors
    sun_dot_map : per-pixel estimate of surface·sun (can be uniform if not available)
    noise_std   : small additive Gaussian noise for realism
    """
    from engine.scene import SEG_COLORS, COMP_INDEX

    # Build reverse colour→component_index map
    inv = {}
    for comp_name, idx in COMP_INDEX.items():
        c = SEG_COLORS[idx]
        key = tuple(int(round(v * 255)) for v in c[:3])
        inv[key] = idx

    H, W = seg_img_rgb.shape[:2]
    T_img = np.full((H, W), T_ECLIPSE if is_eclipse else THERMAL_PARAMS[4]["T_base"],
                    dtype=np.float32)

    seg_u8 = (np.asarray(seg_img_rgb) * 255).astype(np.uint8) \
        if seg_img_rgb.dtype != np.uint8 else np.asarray(seg_img_rgb)

    for (r, g, b), idx in inv.items():
        mask = (seg_u8[:, :, 0] == r) & (seg_u8[:, :, 1] == g) & (seg_u8[:, :, 2] == b)
        T_img[mask] = part_temperature(idx, float(np.median(sun_dot_map[mask]))
                                       if mask.any() else 0.5, is_eclipse)

    T_img += np.random.normal(0, noise_std * (T_MAX - T_MIN), T_img.shape).astype(np.float32)
    return temp_to_rgb(T_img).astype(np.float32)
