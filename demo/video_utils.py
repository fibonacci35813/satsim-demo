"""Small PIL/OpenCV helpers shared by demo video assembly scripts."""

import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


BG = (8, 12, 20)
TEXT = (225, 236, 255)
MUTED = (150, 170, 195)
ACCENT = (255, 214, 82)


def parse_resolution(text):
    if text is None:
        return None
    if isinstance(text, (list, tuple)):
        return int(text[0]), int(text[1])
    if "x" in text:
        w, h = text.lower().split("x", 1)
    elif "," in text:
        w, h = text.split(",", 1)
    else:
        raise ValueError("resolution must be WIDTHxHEIGHT or WIDTH,HEIGHT")
    return int(w), int(h)


def font(size=18, bold=False):
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf" if bold else
        "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def load_image(path, size=None, fill=BG):
    path = Path(path)
    if not path.exists():
        img = Image.new("RGB", size or (640, 360), fill)
        draw = ImageDraw.Draw(img)
        draw.text((16, 16), f"MISSING: {path.name}", fill=(230, 80, 80), font=font(16, True))
        return img
    img = Image.open(path).convert("RGB")
    if size:
        img = contain(img, size)
    return img


def contain(img, size, fill=BG):
    w, h = size
    src_w, src_h = img.size
    scale = min(w / src_w, h / src_h)
    nw, nh = max(1, int(src_w * scale)), max(1, int(src_h * scale))
    resized = img.resize((nw, nh), Image.BILINEAR)
    out = Image.new("RGB", (w, h), fill)
    out.paste(resized, ((w - nw) // 2, (h - nh) // 2))
    return out


def cover(img, size):
    w, h = size
    src_w, src_h = img.size
    scale = max(w / src_w, h / src_h)
    nw, nh = max(1, int(src_w * scale)), max(1, int(src_h * scale))
    resized = img.resize((nw, nh), Image.BILINEAR)
    left = max(0, (nw - w) // 2)
    top = max(0, (nh - h) // 2)
    return resized.crop((left, top, left + w, top + h))


def draw_text(draw, xy, text, size=18, color=TEXT, bold=False, anchor=None):
    draw.text(xy, text, fill=color, font=font(size, bold), anchor=anchor)


def write_video(frames, out_path, fps):
    frames = list(frames)
    if not frames:
        raise RuntimeError(f"No frames supplied for video: {out_path}")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    first = np.array(frames[0].convert("RGB"))
    h, w = first.shape[:2]
    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps),
        (w, h),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer for {out_path}")
    for frame in frames:
        arr = np.array(frame.convert("RGB"))
        if arr.shape[:2] != (h, w):
            frame = frame.resize((w, h), Image.BILINEAR)
            arr = np.array(frame.convert("RGB"))
        writer.write(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
    writer.release()
    return out_path


def read_video_frames(path, size, max_frames=None):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not read video: {path}")
    out = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        out.append(cover(Image.fromarray(rgb), size))
        if max_frames is not None and len(out) >= max_frames:
            break
    cap.release()
    return out
