"""
Synthetic-data engine -- stage 2 (CPython): sensor-domain effects + labels.

Takes the clean, alpha-matted renders from datagen/render_samples.py and applies
the imaging-chain nuisance variables, re-rollable without touching Blender:

  * background  : black / stars / Earth limb / full Earth (composited via alpha)
  * lens        : barrel/pincushion distortion (applied to RGB, mask, thermal,
                  and the keypoint coordinates together so labels stay aligned)
  * visible     : exposure, gain, PSF blur, motion blur, defocus, vignetting,
                  shot + read noise, dark current, hot/dead pixels, bloom,
                  quantisation, JPEG compression
  * thermal     : detector downscale (IFOV), thermal blur, NETD noise,
                  saturation, dead pixels

Outputs per sample:
  images/<stem>.jpg     final visible frame
  thermal/<stem>.png    final thermal frame
  masks/<stem>.png      ground-truth component segmentation (kept aligned)
and a merged labels.jsonl (geometry labels + the sensor parameters used).

Run:  python datagen/sensor_effects.py --dataset-id demo
"""

import argparse
import io
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
CFG_RANDOM = REPO / "datagen" / "randomize.yaml"
EARTH_TEX = REPO / "assets" / "textures" / "earth" / "earth_daymap_2k.jpg"


def _u(rng, lo_hi):
    return float(rng.uniform(lo_hi[0], lo_hi[1]))


# ── backgrounds ───────────────────────────────────────────────────────────────
def _pick_background(rng, weights):
    keys, w = list(weights.keys()), np.array(list(weights.values()), dtype=float)
    return keys[int(rng.choice(len(keys), p=w / w.sum()))]


def _earth_image(size):
    if EARTH_TEX.exists():
        im = cv2.cvtColor(np.asarray(Image.open(EARTH_TEX).convert("RGB")), cv2.COLOR_RGB2BGR)
        return im
    return None


def _make_background(kind, size, rng, cfg):
    w, h = size
    bg = np.zeros((h, w, 3), dtype=np.float32)
    if kind == "stars":
        dens = _u(rng, cfg["star_density"])
        n = int(dens * w * h)
        xs = rng.integers(0, w, n); ys = rng.integers(0, h, n)
        val = rng.uniform(90, 235, n)
        bg[ys, xs] = np.stack([val, val, np.clip(val + 20, 0, 255)], axis=1)
    elif kind in ("earth_limb", "full_earth"):
        earth = _earth_image(size)
        bright = _u(rng, cfg["earth_brightness"])
        if earth is not None:
            eh, ew = earth.shape[:2]
            if kind == "full_earth":
                scale = max(w / ew, h / eh)
                rz = cv2.resize(earth, (int(ew * scale), int(eh * scale)))
                y0 = rng.integers(0, max(1, rz.shape[0] - h)); x0 = rng.integers(0, max(1, rz.shape[1] - w))
                bg = rz[y0:y0 + h, x0:x0 + w].astype(np.float32) * bright
            else:  # earth_limb: a large disc low in frame, rest black space
                disc = np.zeros((h, w, 3), np.float32)
                R = int(max(w, h) * rng.uniform(0.9, 1.4))
                cx = int(w * rng.uniform(0.2, 0.8)); cy = int(h * rng.uniform(1.0, 1.6))
                tex = cv2.resize(earth, (2 * R, 2 * R)).astype(np.float32) * bright
                mask = np.zeros((h, w), np.uint8)
                cv2.circle(mask, (cx, cy), R, 255, -1)
                ys, xs = np.where(mask > 0)
                tx = np.clip(xs - (cx - R), 0, 2 * R - 1); ty = np.clip(ys - (cy - R), 0, 2 * R - 1)
                disc[ys, xs] = tex[ty, tx]
                bg = disc
                # a few stars in the black
                n = int(0.0015 * w * h)
                sx = rng.integers(0, w, n); sy = rng.integers(0, h, n)
                sv = rng.uniform(80, 200, n)
                keep = mask[sy, sx] == 0
                bg[sy[keep], sx[keep]] = np.stack([sv, sv, sv], axis=1)[keep]
    return bg  # float32 BGR 0..255


def _composite(rgba, bg):
    rgb = rgba[:, :, :3].astype(np.float32)
    a = (rgba[:, :, 3:4].astype(np.float32)) / 255.0
    return bg * (1 - a) + rgb * a


# ── geometric: lens distortion applied to all modalities + keypoints ──────────
def _distort_maps(K, k1, w, h):
    fx, fy, cx, cy = K[0][0], K[1][1], K[0][2], K[1][2]
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    x = (xx - cx) / fx; y = (yy - cy) / fy
    r2 = x * x + y * y
    # inverse (distorted-pixel -> ideal source) approx for small k1
    factor = 1.0 - k1 * r2
    map_x = (x * factor) * fx + cx
    map_y = (y * factor) * fy + cy
    return map_x, map_y


def _distort_points(uv, K, k1):
    fx, fy, cx, cy = K[0][0], K[1][1], K[0][2], K[1][2]
    out = []
    for u, v in uv:
        x = (u - cx) / fx; y = (v - cy) / fy
        r2 = x * x + y * y
        f = 1.0 + k1 * r2
        out.append([x * f * fx + cx, y * f * fy + cy])
    return out


# ── visible-camera effects ────────────────────────────────────────────────────
def _apply_visible(img, rng, cfg, K):
    h, w = img.shape[:2]
    img = img.astype(np.float32)
    img *= _u(rng, cfg["exposure"])

    sigma = _u(rng, cfg["psf_sigma_px"])
    img = cv2.GaussianBlur(img, (0, 0), sigma)
    if rng.random() < cfg.get("defocus_probability", 0.0):
        img = cv2.GaussianBlur(img, (0, 0), _u(rng, cfg["defocus_sigma_px"]))
    mb = _u(rng, cfg["motion_blur_px"]) + _u(rng, cfg["jitter_px"])
    if mb >= 1.5:
        klen = int(mb) | 1
        ang = rng.uniform(0, np.pi)
        ker = np.zeros((klen, klen), np.float32)
        cv2.line(ker, (0, klen // 2), (klen - 1, klen // 2), 1.0, 1)
        M = cv2.getRotationMatrix2D((klen / 2, klen / 2), np.degrees(ang), 1.0)
        ker = cv2.warpAffine(ker, M, (klen, klen)); ker /= ker.sum() + 1e-9
        img = cv2.filter2D(img, -1, ker)

    img *= _u(rng, cfg["gain"])

    vs = _u(rng, cfg["vignette_strength"])
    if vs > 0.01:
        yy, xx = np.mgrid[0:h, 0:w]
        r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
        img *= (1 - vs * np.clip(r, 0, 1)[..., None] ** 2)

    if rng.random() < cfg.get("bloom_probability", 0.0):
        thr = cfg.get("bloom_threshold", 0.85) * 255
        bright = np.clip(img.max(axis=2, keepdims=True) - thr, 0, None)
        img = img + cv2.GaussianBlur(bright.repeat(3, axis=2), (0, 0), 6.0) * 0.6

    # photon (shot) + read + dark
    img = np.clip(img, 0, None)
    shot = _u(rng, cfg["shot_noise_scale"])
    img = img + rng.normal(0, 1, img.shape).astype(np.float32) * np.sqrt(img) * shot * 0.5
    img = img + rng.normal(0, _u(rng, cfg["read_noise_std"]), img.shape).astype(np.float32)
    img = img + _u(rng, cfg["dark_current_dn"])

    img = np.clip(img, 0, 255)
    # hot / dead pixels
    n_hot = int(_u(rng, cfg["hot_pixel_frac"]) * w * h)
    if n_hot:
        img[rng.integers(0, h, n_hot), rng.integers(0, w, n_hot)] = 255
    n_dead = int(_u(rng, cfg["dead_pixel_frac"]) * w * h)
    if n_dead:
        img[rng.integers(0, h, n_dead), rng.integers(0, w, n_dead)] = 0

    bits = int(cfg.get("bit_depth", 8))
    if bits < 8:
        levels = 2 ** bits
        img = np.round(img / 255 * (levels - 1)) / (levels - 1) * 255

    img = img.astype(np.uint8)
    q = int(_u(rng, cfg["jpeg_quality"]))
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    if ok:
        img = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return img, dict(psf_sigma_px=sigma, motion_blur_px=mb, vignette=vs, jpeg_quality=q)


# ── thermal synthesis + detector effects ─────────────────────────────────────
# Per-component steady-state temperature model (K): shadowed side sits at T_base
# (residual/internal heat), the sun-facing side adds up to T_sun scaled by the
# local surface's solar incidence angle. Mirrors engine/scene.py THERMAL_PARAMS.
_THERMAL_PARAMS = {"body": (280.0, 30.0), "panel": (270.0, 20.0),
                   "antenna": (285.0, 45.0), "other": (265.0, 25.0)}
_T_ECLIPSE, _T_SPACE = 200.0, 175.0
_T_MIN, _T_MAX = 175.0, 345.0
_SEG_PALETTE = {"body": (255, 51, 51), "panel": (51, 51, 255),
                "antenna": (255, 204, 51), "other": (153, 153, 153)}


def _component_id_map(seg_rgb):
    """Per-pixel component index (0=background, else 1..4) by nearest SEG colour."""
    h, w = seg_rgb.shape[:2]
    fg = seg_rgb.sum(axis=2) > 24
    ids = np.zeros((h, w), np.int8)
    names = ["body", "panel", "antenna", "other"]
    pal = np.array([_SEG_PALETTE[n] for n in names], dtype=np.int16)
    flat = seg_rgb[fg].astype(np.int16)
    if len(flat):
        d = np.stack([np.abs(flat - pal[k]).sum(1) for k in range(4)], axis=1)
        ids[fg] = np.argmin(d, axis=1) + 1
    return ids


def _synthesize_thermal(seg_rgb, normal_bgr, sun_vec, eclipse, rng, cfg, K_full):
    """Radiometric temperature field -> low-res LWIR detector -> IR colormap."""
    h, w = seg_rgb.shape[:2]
    comp = _component_id_map(seg_rgb)
    # decode world normal (BGR image stores RGB-encoded N*0.5+0.5)
    n = normal_bgr[:, :, ::-1].astype(np.float32) / 255.0 * 2.0 - 1.0
    nn = np.linalg.norm(n, axis=2, keepdims=True)
    n = n / (nn + 1e-6)
    sun = np.asarray(sun_vec, dtype=np.float32)
    ndot = np.clip((n * sun).sum(axis=2), 0.0, 1.0)  # solar incidence

    T = np.full((h, w), _T_SPACE, dtype=np.float32)  # cold space background
    names = ["body", "panel", "antenna", "other"]
    for k, name in enumerate(names, start=1):
        m = comp == k
        if not m.any():
            continue
        base, sun_gain = _THERMAL_PARAMS[name]
        if eclipse:
            # everything relaxes toward eclipse temp, faint residual per-component
            T[m] = _T_ECLIPSE + (base - 270.0) * 0.2
        else:
            T[m] = base + sun_gain * ndot[m]

    Tn = np.clip((T - _T_MIN) / (_T_MAX - _T_MIN), 0.0, 1.0)  # 0..1 radiometric

    # ── low-resolution LWIR detector: integrate the full-res radiometric field
    #    down to the native thermal array (INTER_AREA = per-pixel radiance
    #    integration over the larger IFOV), then the detector chain runs at that
    #    coarse native resolution. The frame is SAVED at native size. ──
    nw, nh = int(cfg["native_resolution"][0]), int(cfg["native_resolution"][1])
    extra = int(rng.choice(cfg.get("extra_downscale_choices", [1])))
    tw, th = max(8, nw // extra), max(8, nh // extra)
    small = cv2.resize(Tn, (tw, th), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), _u(rng, cfg["thermal_blur_sigma_px"]))
    small = small + rng.normal(0, _u(rng, cfg["netd_std"]) / 255.0, small.shape).astype(np.float32)
    if rng.random() < cfg.get("saturation_probability", 0.0):
        small = small * 1.6
    n_dead = int(_u(rng, cfg["dead_pixel_frac"]) * small.size)
    if n_dead:
        small[rng.integers(0, small.shape[0], n_dead), rng.integers(0, small.shape[1], n_dead)] = 0.0

    gray = (np.clip(small, 0, 1) * 255).astype(np.uint8)
    ir = cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)  # standard "ironbow" IR palette
    # intrinsics for the coarse thermal detector (same optical axis / FOV as the
    # visible camera, just fewer pixels): scale K by the resolution ratio.
    sx, sy = tw / float(w), th / float(h)
    K_th = [[K_full[0][0] * sx, 0, K_full[0][2] * sx],
            [0, K_full[1][1] * sy, K_full[1][2] * sy],
            [0, 0, 1.0]]
    return ir, dict(native_resolution=[tw, th],
                    intrinsics=dict(K=K_th, width=tw, height=th),
                    visible_to_thermal_scale=[sx, sy])


def _bbox_from_mask(mask):
    lum = mask.sum(axis=2)
    ys, xs = np.where(lum > 24)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-id", default="demo")
    ap.add_argument("--output-root", default=str(REPO / "outputs" / "datagen"))
    ap.add_argument("--config", default=str(CFG_RANDOM))
    ap.add_argument("--seed", type=int, default=None)
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    cfg = yaml.safe_load(open(args.config))
    ds = Path(args.output_root) / args.dataset_id
    geo_labels = ds / "labels_geometry.jsonl"
    if not geo_labels.exists():
        raise FileNotFoundError(f"{geo_labels} missing; run datagen/render_samples.py first")

    for sub in ("images", "thermal", "masks"):
        (ds / sub).mkdir(parents=True, exist_ok=True)

    seed = args.seed if args.seed is not None else int(cfg.get("seed", 0)) + 777
    rng = np.random.default_rng(seed)
    vcfg, tcfg, bcfg = cfg["visible_sensor"], cfg["thermal_sensor"], cfg["background"]

    out_labels = ds / "labels.jsonl"
    n = 0
    with open(geo_labels) as gf, open(out_labels, "w") as of:
        for line in gf:
            rec = json.loads(line)
            stem = rec["stem"]
            K = np.array(rec["intrinsics"]["K"])
            w, h = rec["intrinsics"]["width"], rec["intrinsics"]["height"]

            rgba = cv2.cvtColor(np.asarray(Image.open(ds / "raw" / "rgb" / f"{stem}.png").convert("RGBA")),
                                cv2.COLOR_RGBA2BGRA)
            seg = cv2.cvtColor(np.asarray(Image.open(ds / "raw" / "seg" / f"{stem}.png").convert("RGB")),
                               cv2.COLOR_RGB2BGR)
            normal = cv2.cvtColor(np.asarray(Image.open(ds / "raw" / "normal" / f"{stem}.png").convert("RGB")),
                                  cv2.COLOR_RGB2BGR)

            kind = _pick_background(rng, bcfg["weights"])
            bg = _make_background(kind, (w, h), rng, bcfg)
            comp = _composite(rgba, bg)

            # lens distortion on all modalities + keypoints (keeps labels aligned)
            k1 = _u(rng, vcfg["lens_distortion_k1"])
            if abs(k1) > 1e-4:
                mx, my = _distort_maps(K.tolist(), k1, w, h)
                comp = cv2.remap(comp, mx, my, cv2.INTER_LINEAR)
                seg = cv2.remap(seg, mx, my, cv2.INTER_NEAREST)
                normal = cv2.remap(normal, mx, my, cv2.INTER_NEAREST)
                for kp in rec["keypoints"]:
                    du, dv = _distort_points([kp["uv"]], K.tolist(), k1)[0]
                    kp["uv"] = [float(du), float(dv)]
                    kp["in_frame"] = bool(0 <= du < w and 0 <= dv < h) and kp["in_frame"]
                    kp["visible"] = bool(kp["in_frame"] and not kp["occluded"])

            sun_vec = rec["illumination"]["sun_vec_target_to_sun"]
            eclipse = rec["illumination"]["eclipse"]
            vis, vparams = _apply_visible(comp, rng, vcfg, K.tolist())
            thf, tparams = _synthesize_thermal(cv2.cvtColor(seg, cv2.COLOR_BGR2RGB), normal,
                                               sun_vec, eclipse, rng, tcfg, K.tolist())

            cv2.imwrite(str(ds / "images" / f"{stem}.jpg"), vis)
            cv2.imwrite(str(ds / "thermal" / f"{stem}.png"), thf)
            cv2.imwrite(str(ds / "masks" / f"{stem}.png"), seg)

            rec["segmentation"]["bbox_xyxy"] = _bbox_from_mask(cv2.cvtColor(seg, cv2.COLOR_BGR2RGB))
            rec["num_keypoints_visible"] = int(sum(1 for kp in rec["keypoints"] if kp["visible"]))
            rec["sensor"] = dict(background=kind, lens_distortion_k1=k1, **vparams,
                                 thermal_native_resolution=tparams["native_resolution"])
            rec["thermal"] = dict(
                intrinsics=tparams["intrinsics"],
                visible_to_thermal_scale=tparams["visible_to_thermal_scale"],
                note="LWIR detector shares the visible optical axis/FOV and lens_distortion_k1; "
                     "map a visible pixel to thermal by multiplying by visible_to_thermal_scale",
            )
            of.write(json.dumps(rec) + "\n")
            n += 1
            tw, th_ = tparams["native_resolution"]
            print(f"[sensor] {stem}  bg={kind:11s}  k1={k1:+.3f}  "
                  f"psf={vparams['psf_sigma_px']:.2f}  mb={vparams['motion_blur_px']:.1f}  "
                  f"thermal={tw}x{th_}  kp_vis={rec['num_keypoints_visible']}")

    print(f"[sensor] processed {n} samples -> {out_labels}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
