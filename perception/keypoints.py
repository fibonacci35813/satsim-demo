"""
perception/keypoints.py
=======================
Heatmap-based keypoint detector.
Input : H×W×3 fused/RGB image
Output: N_KP heatmaps (one per keypoint), argmax → 2-D pixel location + confidence.

Architecture: small ResNet-style encoder + bilinear upsampling head.

Train:
    python perception/keypoints.py --train
Inference:
    python perception/keypoints.py --infer path/to/frame.png
"""

import os, sys, json, glob, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from orchestrator.run_paths import DEFAULT_RUN_ID, ensure_run_tree, resolve_run_root

REPO   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRAMES = os.path.join(REPO, "outputs", "frames")
LABELS = os.path.join(FRAMES, "labels.json")
CKPT   = os.path.join(REPO, "outputs", "kp_net.pt")
IMG_W, IMG_H = 320, 180
HM_W,  HM_H  = 80,  45     # heatmap output size (1/4 input)
SIGMA_PX      = 5           # Gaussian sigma for ground-truth heatmaps (in heatmap space)


# ── ground-truth heatmap generation ──────────────────────────────────────────
def _make_heatmaps(kps_2d, valid, H=HM_H, W=HM_W, src_H=IMG_H, src_W=IMG_W, sigma=SIGMA_PX):
    """
    kps_2d : (N_KP, 2)  pixel coords in src_W×src_H space
    valid  : (N_KP,)    bool
    Returns (N_KP, H, W) float32 heatmaps in [0,1].
    """
    N = len(kps_2d)
    hm = np.zeros((N, H, W), dtype=np.float32)
    sx, sy = W / src_W, H / src_H
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    for k in range(N):
        if not valid[k]:
            continue
        ux = kps_2d[k][0] * sx
        uy = kps_2d[k][1] * sy
        g  = np.exp(-((xs - ux)**2 + (ys - uy)**2) / (2 * sigma**2))
        hm[k] = g / (g.max() + 1e-8)
    return hm


# ── model ─────────────────────────────────────────────────────────────────────
class _Block(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(ch)
    def forward(self, x):
        return F.relu(self.bn(self.c1(x)) + x, inplace=True)


class KPNet(nn.Module):
    def __init__(self, n_kp, in_ch=3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 32, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(True),
            nn.MaxPool2d(2),
        )
        self.body = nn.Sequential(
            _Block(32), _Block(32),
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(True),
            _Block(64), _Block(64),
        )
        self.head = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(64, n_kp, 1),
            nn.Sigmoid(),
        )
        self.n_kp = n_kp

    def forward(self, x):
        feat = self.body(self.stem(x))
        # Upsample to fixed heatmap size to avoid off-by-one from floor division
        feat = F.interpolate(feat, size=(HM_H, HM_W), mode='bilinear', align_corners=False)
        return torch.sigmoid(self.head[1](feat))  # head[1] is the 1x1 Conv2d


# ── dataset ───────────────────────────────────────────────────────────────────
class KPDataset(Dataset):
    def __init__(self, img_paths, kps_list, valids_list):
        self.imgs   = img_paths
        self.kps    = kps_list      # list of (N_KP,2) arrays
        self.valids = valids_list   # list of (N_KP,) bool arrays

    def __len__(self): return len(self.imgs)

    def __getitem__(self, i):
        img = np.array(Image.open(self.imgs[i]).convert("RGB")
                       .resize((IMG_W, IMG_H), Image.BILINEAR), dtype=np.float32) / 255.0
        img = torch.from_numpy(img.transpose(2, 0, 1))
        hm  = _make_heatmaps(self.kps[i], self.valids[i])
        hm  = torch.from_numpy(hm)
        return img, hm


def _build_dataset(frames_dir, labels_path, split=0.85):
    with open(labels_path) as f:
        labels = json.load(f)

    fused = sorted(glob.glob(os.path.join(frames_dir, "frame_*_fused.png")))
    if not fused:
        fused = sorted(glob.glob(os.path.join(frames_dir, "frame_*_rgb.png")))
    if not fused:
        raise RuntimeError("No images found — run render_sequence.py first.")

    label_map = {l["frame"]: l for l in labels}
    imgs, kps, valids = [], [], []
    for p in fused:
        idx = int(os.path.basename(p).split("_")[1])
        if idx not in label_map:
            continue
        lb = label_map[idx]
        imgs.append(p)
        kps.append(np.array(lb["keypoints_2d"], dtype=np.float32))
        valids.append(np.array(lb["keypoints_valid"], dtype=bool))

    cut  = int(len(imgs) * split)
    return (KPDataset(imgs[:cut], kps[:cut], valids[:cut]),
            KPDataset(imgs[cut:], kps[cut:], valids[cut:]))


# ── training / inference ──────────────────────────────────────────────────────
def train(epochs=30, batch=4, lr=1e-3, frames_dir=FRAMES,
          labels_path=LABELS, ckpt=CKPT):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tr_ds, va_ds = _build_dataset(frames_dir, labels_path)
    n_kp = tr_ds.kps[0].shape[0]
    print(f"Keypoint detector: {n_kp} keypoints, training on {device}")
    print(f"  train: {len(tr_ds)}  val: {len(va_ds)}")

    model   = KPNet(n_kp).to(device)
    opt     = torch.optim.Adam(model.parameters(), lr=lr)
    sched   = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    loss_fn = nn.MSELoss()
    tr_ld   = DataLoader(tr_ds, batch_size=batch, shuffle=True,  num_workers=2)
    va_ld   = DataLoader(va_ds, batch_size=batch, shuffle=False, num_workers=2)

    best_loss = 1e9
    for ep in range(1, epochs + 1):
        model.train()
        tl = 0.0
        for imgs, hms in tr_ld:
            imgs, hms = imgs.to(device), hms.to(device)
            opt.zero_grad()
            loss = loss_fn(model(imgs), hms)
            loss.backward()
            opt.step()
            tl += loss.item()
        sched.step()

        model.eval()
        vl = 0.0
        with torch.no_grad():
            for imgs, hms in va_ld:
                vl += loss_fn(model(imgs.to(device)), hms.to(device)).item()
        vl /= max(len(va_ld), 1)
        print(f"  ep {ep:3d}/{epochs}  tr_loss={tl/len(tr_ld):.5f}  val_loss={vl:.5f}")
        if vl < best_loss:
            best_loss = vl
            torch.save({"state": model.state_dict(), "n_kp": n_kp}, ckpt)
    print(f"Best val loss: {best_loss:.5f}  →  {ckpt}")


def infer(img_path, ckpt=CKPT, threshold=0.3):
    """Return (kps_2d Nx2, confidences N) in original image pixel space."""
    saved = torch.load(ckpt, map_location="cpu")
    n_kp  = saved["n_kp"]
    model = KPNet(n_kp)
    model.load_state_dict(saved["state"])
    model.eval()

    img = np.array(Image.open(img_path).convert("RGB")
                   .resize((IMG_W, IMG_H), Image.BILINEAR), dtype=np.float32) / 255.0
    t   = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0)
    with torch.no_grad():
        hm = model(t).squeeze(0).numpy()   # (N_KP, HM_H, HM_W)

    # argmax in heatmap space → scale to image space
    kps, confs = [], []
    for k in range(n_kp):
        flat = hm[k].argmax()
        hy, hx = divmod(int(flat), HM_W)
        conf = float(hm[k, hy, hx])
        kps.append([hx / HM_W * IMG_W, hy / HM_H * IMG_H])
        confs.append(conf if conf >= threshold else -1.0)
    return np.array(kps), np.array(confs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train",   action="store_true")
    ap.add_argument("--infer",   type=str, default=None)
    ap.add_argument("--epochs",  type=int, default=30)
    ap.add_argument("--batch",   type=int, default=4)
    ap.add_argument("--frames",  type=str, default=None)
    ap.add_argument("--labels",  type=str, default=None)
    ap.add_argument("--ckpt",    type=str, default=None)
    ap.add_argument("--run-id", default=DEFAULT_RUN_ID)
    ap.add_argument("--output-root", default=None)
    args = ap.parse_args()

    run_root = resolve_run_root(args.run_id, args.output_root)
    ensure_run_tree(run_root)
    frames_dir = args.frames or os.path.join(run_root, "relative", "frames")
    labels_path = args.labels or os.path.join(frames_dir, "labels.json")
    ckpt = args.ckpt or os.path.join(run_root, "relative", "perception", "kp_net.pt")

    if args.train:
        train(epochs=args.epochs, batch=args.batch,
              frames_dir=frames_dir, labels_path=labels_path, ckpt=ckpt)
    elif args.infer:
        kps, confs = infer(args.infer, ckpt=ckpt)
        for i, (xy, c) in enumerate(zip(kps, confs)):
            print(f"  kp{i:02d}: ({xy[0]:.1f},{xy[1]:.1f})  conf={c:.3f}"
                  + ("  [BELOW THRESHOLD]" if c < 0 else ""))
    else:
        ap.print_help()
