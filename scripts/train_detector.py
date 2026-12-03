"""Train the step detector on videos 1-32 and keep the epoch with the lowest validation loss (33-40).
Fine-tunes ResNet-50 by default, --mode frozen is a logistic regression fallback

python scripts/train_detector.py [--mode frozen] [--tools] [--epochs N] [--limit N --out DIR for a quick test]
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from surgnotes.config import load_config
from surgnotes.detector import (EveryKth, Frames, class_weights, features, get_device, loader, resnet50,
                                run_epoch, weighted_loss)
from surgnotes.labels import PHASES
from surgnotes.runs import Log, preflight, save


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def finetune(cfg, args, train, val, ckpt_dir, log_dir, log):
    dc, dev = cfg["detector"], get_device()
    name = "resnet50_tools" if args.tools else "resnet50"
    log_name = "train_finetune_tools.json" if args.tools else "train_finetune.json"
    w = class_weights(train.labels())
    net = resnet50(tools=args.tools).to(dev)
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=dev), reduction="sum")
    opt = torch.optim.AdamW(net.parameters(), lr=dc["lr"], weight_decay=1e-4)
    epochs = args.epochs or dc["epochs"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    val_batches = loader(val, 128)
    # every k-th second per epoch, shifted by one each time
    sampler = EveryKth(train.seconds(), dc["train_every"], cfg["seed"])
    train_batches = loader(train, dc["batch"], sampler=sampler)

    history, best = [], None
    for epoch in range(1, epochs + 1):
        t = time.time()
        sampler.set_epoch(epoch)
        tr = run_epoch(net, train_batches, loss_fn, dev, opt)
        va = run_epoch(net, val_batches, loss_fn, dev)
        sched.step()
        history.append({"epoch": epoch, "offset": sampler.offset(), "n_frames": len(sampler), "train_loss": tr[0],
                        "train_acc": tr[1], "val_loss": va[0], "val_acc": va[1], "val_balanced_acc": va[2],
                        "train_tool_loss": tr[3], "val_tool_loss": va[3], "seconds": round(time.time() - t)})
        if best is None or va[0] < history[best - 1]["val_loss"]:
            best = epoch
            torch.save(net.state_dict(), ckpt_dir / f"{name}_best.pt")
        save(log_dir / log_name, {"mode": "finetune", "tools": args.tools, "settings": dc,
                                  "class_weights": w.tolist(), "n_train": len(train), "n_val": len(val),
                                  "best_epoch": best, "history": history})
        tools = f" | tool loss {tr[3]:.3f} / {va[3]:.3f}" if args.tools else ""
        log(f"epoch {epoch}/{epochs}: train loss {tr[0]:.3f} acc {tr[1]:.3f} | val loss {va[0]:.3f} "
            f"acc {va[1]:.3f} balanced {va[2]:.3f}{tools} | {time.time() - t:.0f} s" + (" *" if best == epoch else ""))
    log(f"best epoch {best}, saved to {ckpt_dir / f'{name}_best.pt'}")


def frozen(cfg, args, train, val, ckpt_dir, log_dir, log):
    from sklearn.linear_model import LogisticRegression

    dev = get_device()
    net = resnet50().to(dev)
    t = time.time()
    xtr, xva = features(net, train, dev), features(net, val, dev)
    ytr, yva = train.labels(), val.labels()
    log(f"features for {len(xtr) + len(xva)} frames in {time.time() - t:.0f} s")
    mean, std = xtr.mean(0), xtr.std(0) + 1e-6
    xtr, xva = (xtr - mean) / std, (xva - mean) / std
    w = class_weights(ytr)

    tried, best = [], None
    for c in (0.01, 0.1, 1.0):
        t = time.time()
        lr = LogisticRegression(C=c, max_iter=2000, class_weight={k: w[k] for k in np.unique(ytr)})
        lr.fit(xtr, ytr)
        p = np.zeros((len(xva), len(PHASES)))
        p[:, lr.classes_] = lr.predict_proba(xva)
        loss = weighted_loss(p, yva, w)
        pred = p.argmax(1)
        balanced = np.mean([(pred[yva == k] == k).mean() for k in np.unique(yva)])
        tried.append({"C": c, "val_loss": loss, "val_acc": float((pred == yva).mean()), "val_balanced_acc": float(balanced)})
        log(f"C={c}: val loss {loss:.3f} acc {tried[-1]['val_acc']:.3f} balanced {balanced:.3f} | {time.time() - t:.0f} s")
        if best is None or loss < best[0]:
            best = (loss, c, lr)
    _, c, lr = best
    coef = np.zeros((len(PHASES), xtr.shape[1]))
    bias = np.full(len(PHASES), -1e9)
    coef[lr.classes_], bias[lr.classes_] = lr.coef_, lr.intercept_
    np.savez(ckpt_dir / "frozen_lr.npz", coef=coef, bias=bias, mean=mean, std=std)
    save(log_dir / "train_frozen.json", {"mode": "frozen", "class_weights": w.tolist(), "n_train": len(train),
                                        "n_val": len(val), "best_C": c, "tried": tried})
    log(f"best C={c}, saved to {ckpt_dir / 'frozen_lr.npz'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["finetune", "frozen"], default="finetune")
    ap.add_argument("--tools", action="store_true", help="also learn which tools are in view (finetune only)")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--limit", type=int, help="use only the first N frames of each split (quick test)")
    ap.add_argument("--out", help="folder for the model and log instead of the usual ones (quick test)")
    ap.add_argument("--allow-battery", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    preflight(cfg, args.allow_battery)
    set_seed(cfg["seed"])
    dc = cfg["detector"]
    splits = json.loads((cfg["paths"]["data"] / "splits.json").read_text())
    root = cfg["paths"]["data"] / "frames_1fps"
    ckpt_dir = Path(args.out) if args.out else cfg["paths"]["data"] / "detector"
    log_dir = Path(args.out) if args.out else cfg["paths"]["outputs"] / "detector"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    tune = args.mode == "finetune"
    if args.tools and not tune:
        raise SystemExit("--tools only works with --mode finetune")
    log = Log(cfg, f"train_{args.mode}" + ("_tools" if args.tools else ""))
    train = Frames(root, splits["train"], train=tune, every=1 if tune else dc["train_every"], limit=args.limit,
                   tools=args.tools)
    val = Frames(root, splits["val"], every=dc["val_every"], limit=args.limit, tools=args.tools)
    log(f"{args.mode}: {len(train)} training frames" + (f" (1/{dc['train_every']} per epoch)" if tune else "")
        + f", {len(val)} validation frames, on {get_device()}")
    (finetune if args.mode == "finetune" else frozen)(cfg, args, train, val, ckpt_dir, log_dir, log)


if __name__ == "__main__":
    main()
