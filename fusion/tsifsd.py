"""
fusion/tsifsd.py
================
Two-Scale Image Fusion with Saliency-Driven blending (TSIFSD).
Pure NumPy + OpenCV — no Blender, no PyTorch dependency.

Algorithm:
  1. Upscale TIR to VIS resolution (bicubic).
  2. Decompose each image: base = Gaussian blur, detail = image - base.
  3. Compute per-pixel saliency: |Laplacian| smoothed with a Gaussian.
  4. Normalised weight maps: w_vis = s_vis / (s_vis + s_tir + ε).
  5. Fuse: detail = weighted blend; base = weighted blend; output = base + detail.
  6. Clip to [0, 1].
"""

import cv2
import numpy as np


def _to_gray_float(img):
    """Accept H×W or H×W×C uint8/float; return H×W float32 in [0,1]."""
    img = np.asarray(img, dtype=np.float32)
    if img.max() > 1.5:
        img /= 255.0
    if img.ndim == 3:
        img = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY) / 255.0
    return img.astype(np.float32)


def _saliency(img, sigma):
    """Smoothed absolute Laplacian as saliency map."""
    lap = cv2.Laplacian(img, cv2.CV_32F)
    sal = np.abs(lap)
    k   = max(3, int(4 * sigma + 1) | 1)   # odd kernel
    return cv2.GaussianBlur(sal, (k, k), sigma)


def fuse(vis, tir, sigma_base=15, sigma_sal=5):
    """
    Fuse a visible-band image and a thermal image.

    Parameters
    ----------
    vis  : ndarray  H×W or H×W×C, uint8 or float — visible-band frame
    tir  : ndarray  H×W or H×W×C, uint8 or float — thermal frame
           (any resolution; will be upscaled to match vis)
    sigma_base : Gaussian sigma for base-layer extraction
    sigma_sal  : Gaussian sigma for saliency smoothing

    Returns
    -------
    fused : ndarray H×W float32 in [0,1]
    """
    vis_g = _to_gray_float(vis)
    tir_g = _to_gray_float(tir)
    H, W  = vis_g.shape

    # 1. upscale TIR
    if tir_g.shape != vis_g.shape:
        tir_g = cv2.resize(tir_g, (W, H), interpolation=cv2.INTER_CUBIC)
        tir_g = np.clip(tir_g, 0, 1)

    # 2. two-scale decomposition
    kb = max(3, int(4 * sigma_base + 1) | 1)
    vis_base   = cv2.GaussianBlur(vis_g, (kb, kb), sigma_base)
    tir_base   = cv2.GaussianBlur(tir_g, (kb, kb), sigma_base)
    vis_detail = vis_g - vis_base
    tir_detail = tir_g - tir_base

    # 3. saliency maps
    vis_sal = _saliency(vis_g, sigma_sal)
    tir_sal = _saliency(tir_g, sigma_sal)

    # 4. weight maps
    denom = vis_sal + tir_sal + 1e-8
    w_vis = vis_sal / denom
    w_tir = tir_sal / denom

    # 5. fuse
    fused = (w_vis * vis_base   + w_tir * tir_base
           + w_vis * vis_detail + w_tir * tir_detail)

    return np.clip(fused, 0.0, 1.0).astype(np.float32)


def fuse_rgb(vis_rgb, tir_rgb, sigma_base=15, sigma_sal=5):
    """
    Fuse colour images.  Converts to grayscale internally, then broadcasts
    the fused grayscale back to RGB (suitable for display and the perception net).
    Returns H×W×3 float32 in [0,1].
    """
    gray = fuse(vis_rgb, tir_rgb, sigma_base=sigma_base, sigma_sal=sigma_sal)
    return np.stack([gray, gray, gray], axis=-1)
