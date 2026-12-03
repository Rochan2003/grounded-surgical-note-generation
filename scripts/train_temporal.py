"""Train the LoViT-style model on the ResNet-50 features (videos 1-32), keep the best epoch on 33-40.
One AdamW step per video with warm-up and cosine decay (LoViT uses SGD but that needs many steps per video)

python scripts/train_temporal.py [--offline] [--tools] [--epochs N]
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from surgnotes.config import load_config
from surgnotes.detector import class_weights, get_device
from surgnotes.labels import video_name
from surgnotes.runs import Log, preflight, save
from surgnotes.temporal import LoViTStyle, step_loss, transition_map


def load_videos(feat_dir, videos, dev):
    out = []
    for v in videos:
        z = np.load(feat_dir / f"{video_name(v)}.npz")
        y = z["y"].astype(np.int64)
        out.append((torch.tensor(z["feats"], dtype=torch.float32, device=dev), torch.tensor(y, device=dev),
                    torch.tensor(transition_map(y), device=dev)))
    return out


@torch.no_grad()
def evaluate(net, videos, weights):
    """Mean loss and mean per-video accuracy"""
    net.eval()
    losses, accs = [], []
    for f, y, m in videos:
        logits, maps = net(f)
        losses.append(step_loss(logits, maps, y, m, weights).item())
        accs.append((logits.argmax(1) == y).float().mean().item())
    return float(np.mean(losses)), float(np.mean(accs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="let the model look ahead (default: past only, as LoViT)")
    ap.add_argument("--tools", action="store_true", help="use the features from the ResNet-50 trained with tools")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--allow-battery", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    preflight(cfg, args.allow_battery)
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    data = cfg["paths"]["data"]
    splits = json.loads((data / "splits.json").read_text())
    name = ("lovit_offline" if args.offline else "lovit") + ("_tools" if args.tools else "")
    log = Log(cfg, f"train_{name}")
    dev = get_device()

    feat_dir = data / "detector" / ("features_tools" if args.tools else "features")
    train = load_videos(feat_dir, splits["train"], dev)
    val = load_videos(feat_dir, splits["val"], dev)
    w = class_weights(np.concatenate([y.cpu().numpy() for _, y, _ in train]))
    weights = torch.tensor(w, dtype=torch.float32, device=dev)

    net = LoViTStyle(causal=not args.offline).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
    warm = 5

    def factor(e):
        return (e + 1) / warm if e < warm else 0.5 * (1 + math.cos(math.pi * (e - warm) / max(args.epochs - warm, 1)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, factor)
    rng = np.random.default_rng(seed)
    ckpt = data / "detector" / f"{name}.pt"
    best_acc, best_epoch, history = -1.0, 0, []
    log(f"{name}: {sum(p.numel() for p in net.parameters())} parameters, {len(train)} training and "
        f"{len(val)} validation videos")
    for epoch in range(1, args.epochs + 1):
        net.train()
        t, losses = time.time(), []
        for i in rng.permutation(len(train)):
            f, y, m = train[i]
            logits, maps = net(f)
            loss = step_loss(logits, maps, y, m, weights)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        sched.step()
        val_loss, val_acc = evaluate(net, val, weights)
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_loss": val_loss,
                        "val_acc": val_acc, "seconds": round(time.time() - t, 1)})
        if val_acc > best_acc:
            best_acc, best_epoch = val_acc, epoch
            torch.save(net.state_dict(), ckpt)
        log(f"epoch {epoch}: train loss {np.mean(losses):.3f}, val loss {val_loss:.3f}, val acc {val_acc:.3f}"
            f"{' (best)' if best_epoch == epoch else ''}, {time.time() - t:.0f} s")
    save(cfg["paths"]["outputs"] / "detector" / f"train_{name}.json",
         {"model": name, "causal": not args.offline, "class_weights": w.tolist(), "best_epoch": best_epoch,
          "best_val_acc": best_acc, "history": history})
    log(f"best epoch {best_epoch} (val acc {best_acc:.3f}), saved to {ckpt}")


if __name__ == "__main__":
    main()
