"""
perception/segmentation.py
==========================
Lightweight U-Net for per-part segmentation.
Input : H×W×3 RGB (fused or VIS frame)
Output: H×W class-index map  (0=bg, 1=body, 2=panel, 3=antenna, 4=other)

Train:
    python perception/segmentation.py --train
Inference (on a single image):
    python perception/segmentation.py --infer path/to/frame_0000_fused.png
"""

import os, sys, json, glob, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from orchestrator.run_paths import DEFAULT_RUN_ID, ensure_run_tree, resolve_run_root

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRAMES = os.path.join(REPO, "outputs", "frames")
CKPT   = os.path.join(REPO, "outputs", "seg_unet.pt")
N_CLS  = 5                       # 0=background + 4 component classes

# ── SEG colour → class index  (must match engine/scene.SEG_COLORS) ────────────
SEG_COLOR_TO_CLASS = {
    (255, 51,  51):  1,   # body    → red   (1.0,0.2,0.2)
    (51,  51,  255): 2,   # panel   → blue  (0.2,0.2,1.0)
    (255, 204, 51):  3,   # antenna → gold  (1.0,0.8,0.2)
    (153, 153, 153): 4,   # other   → grey  (0.6,0.6,0.6)
}


def seg_png_to_mask(path, H, W):
    """Convert a rendered SEG PNG to a (H,W) int64 class-index mask."""
    img = np.array(Image.open(path).convert("RGB").resize((W, H), Image.NEAREST))
    mask = np.zeros((H, W), dtype=np.int64)
    for rgb, cls in SEG_COLOR_TO_CLASS.items():
        match = (np.abs(img.astype(int) - np.array(rgb)).max(-1) < 20)
        mask[match] = cls
    return mask


# ── U-Net ─────────────────────────────────────────────────────────────────────
class _DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(True),
        )
    def forward(self, x): return self.net(x)


class UNet(nn.Module):
    def __init__(self, in_ch=3, n_cls=N_CLS, base=32):
        super().__init__()
        self.enc1 = _DoubleConv(in_ch, base)
        self.enc2 = _DoubleConv(base,   base*2)
        self.enc3 = _DoubleConv(base*2, base*4)
        self.enc4 = _DoubleConv(base*4, base*8)
        self.pool = nn.MaxPool2d(2)
        self.bot  = _DoubleConv(base*8, base*16)
        self.up4  = nn.ConvTranspose2d(base*16, base*8, 2, stride=2)
        self.dec4 = _DoubleConv(base*16, base*8)
        self.up3  = nn.ConvTranspose2d(base*8, base*4, 2, stride=2)
        self.dec3 = _DoubleConv(base*8, base*4)
        self.up2  = nn.ConvTranspose2d(base*4, base*2, 2, stride=2)
        self.dec2 = _DoubleConv(base*4, base*2)
        self.up1  = nn.ConvTranspose2d(base*2, base, 2, stride=2)
        self.dec1 = _DoubleConv(base*2, base)
        self.head = nn.Conv2d(base, n_cls, 1)

    def forward(self, x):
        _, _, H, W = x.shape
        # Pad to multiples of 16 so skip connections align after 4 pool/upsample rounds
        pad_h = (16 - H % 16) % 16
        pad_w = (16 - W % 16) % 16
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b  = self.bot(self.pool(e4))
        d  = self.dec4(torch.cat([self.up4(b), e4], 1))
        d  = self.dec3(torch.cat([self.up3(d), e3], 1))
        d  = self.dec2(torch.cat([self.up2(d), e2], 1))
        d  = self.dec1(torch.cat([self.up1(d), e1], 1))
        out = self.head(d)
        return out[:, :, :H, :W]


# ── dataset ───────────────────────────────────────────────────────────────────
class SegDataset(Dataset):
    def __init__(self, img_paths, seg_paths, img_size=(320, 180)):
        self.imgs = img_paths
        self.segs = seg_paths
        self.W, self.H = img_size

    def __len__(self): return len(self.imgs)

    def __getitem__(self, i):
        img  = np.array(Image.open(self.imgs[i]).convert("RGB")
                        .resize((self.W, self.H), Image.BILINEAR), dtype=np.float32) / 255.0
        mask = seg_png_to_mask(self.segs[i], self.H, self.W)
        img  = torch.from_numpy(img.transpose(2, 0, 1))
        mask = torch.from_numpy(mask)
        return img, mask


def _build_dataset(frames_dir, split=0.85):
    fused = sorted(glob.glob(os.path.join(frames_dir, "frame_*_fused.png")))
    segs  = [p.replace("_fused.png", "_seg.png") for p in fused]
    pairs = [(f, s) for f, s in zip(fused, segs) if os.path.exists(s)]
    if not pairs:
        # fall back to rgb
        rgbs = sorted(glob.glob(os.path.join(frames_dir, "frame_*_rgb.png")))
        segs = [p.replace("_rgb.png", "_seg.png") for p in rgbs]
        pairs = [(f, s) for f, s in zip(rgbs, segs) if os.path.exists(s)]
    if not pairs:
        raise RuntimeError(f"No (image, seg) pairs found in {frames_dir}.")
    cut = int(len(pairs) * split)
    tr, va = pairs[:cut], pairs[cut:]
    return (SegDataset([p[0] for p in tr], [p[1] for p in tr]),
            SegDataset([p[0] for p in va], [p[1] for p in va]))


def miou(pred, target, n_cls=N_CLS):
    """Mean IoU over classes that appear in target."""
    ious = []
    for c in range(n_cls):
        tp = ((pred == c) & (target == c)).sum().item()
        fp = ((pred == c) & (target != c)).sum().item()
        fn = ((pred != c) & (target == c)).sum().item()
        if (tp + fp + fn) > 0:
            ious.append(tp / (tp + fp + fn))
    return float(np.mean(ious)) if ious else 0.0


def train(epochs=20, batch=4, lr=1e-3, frames_dir=FRAMES, ckpt=CKPT):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training on {device}")
    tr_ds, va_ds = _build_dataset(frames_dir)
    print(f"  train: {len(tr_ds)}  val: {len(va_ds)}")
    tr_ld = DataLoader(tr_ds, batch_size=batch, shuffle=True,  num_workers=2)
    va_ld = DataLoader(va_ds, batch_size=batch, shuffle=False, num_workers=2)

    model = UNet().to(device)
    opt   = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    loss_fn = nn.CrossEntropyLoss()

    best_miou = 0.0
    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for imgs, masks in tr_ld:
            imgs, masks = imgs.to(device), masks.to(device)
            opt.zero_grad()
            logits = model(imgs)
            loss   = loss_fn(logits, masks)
            loss.backward()
            opt.step()
            tr_loss += loss.item()
        sched.step()

        model.eval()
        all_miou = []
        with torch.no_grad():
            for imgs, masks in va_ld:
                imgs, masks = imgs.to(device), masks.to(device)
                pred = model(imgs).argmax(1)
                all_miou.append(miou(pred.cpu(), masks.cpu()))
        vm = float(np.mean(all_miou))
        print(f"  ep {ep:3d}/{epochs}  loss={tr_loss/len(tr_ld):.4f}  val_mIoU={vm:.4f}")
        if vm > best_miou:
            best_miou = vm
            torch.save(model.state_dict(), ckpt)
    print(f"Best val mIoU: {best_miou:.4f}  →  {ckpt}")


def infer(img_path, ckpt=CKPT, img_size=(320, 180)):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model  = UNet().to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()
    W, H = img_size
    img = np.array(Image.open(img_path).convert("RGB")
                   .resize((W, H), Image.BILINEAR), dtype=np.float32) / 255.0
    t   = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).to(device)
    with torch.no_grad():
        pred = model(t).argmax(1).squeeze(0).cpu().numpy()
    return pred


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train",  action="store_true")
    ap.add_argument("--infer",  type=str, default=None)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch",  type=int, default=4)
    ap.add_argument("--frames", type=str, default=None)
    ap.add_argument("--ckpt", type=str, default=None)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--run-id", default=DEFAULT_RUN_ID)
    ap.add_argument("--output-root", default=None)
    args = ap.parse_args()

    run_root = resolve_run_root(args.run_id, args.output_root)
    ensure_run_tree(run_root)
    frames_dir = args.frames or os.path.join(run_root, "relative", "frames")
    ckpt = args.ckpt or os.path.join(run_root, "relative", "perception", "seg_unet.pt")

    if args.train:
        train(epochs=args.epochs, batch=args.batch, frames_dir=frames_dir, ckpt=ckpt)
    elif args.infer:
        pred = infer(args.infer, ckpt=ckpt)
        print(f"Predicted classes: {np.unique(pred)}")
        out = args.out or os.path.join(run_root, "relative", "perception", "seg_pred.png")
        Image.fromarray((pred * 60).astype(np.uint8)).save(out)
        print(f"Saved prediction map → {out}")
    else:
        ap.print_help()
