"""Step detector: ResNet-50 on one frame per second, a frozen-feature fallback, and the smoothed timeline"""
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision import models, transforms

from .labels import CLIP, PHASES, TOOLS, video_name

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def get_device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def read_index(folder):
    with open(Path(folder) / "index.csv") as f:
        return list(csv.DictReader(f))


class Frames(Dataset):
    """1 fps frames with step labels (and tool labels if tools=True)"""

    def __init__(self, root, videos, train=False, every=1, limit=None, tools=False):
        self.items, self.tools = [], tools
        for v in videos:
            folder = Path(root) / video_name(v)
            self.items += [(str(folder / r["file"]), PHASES.index(r["phase"]), int(r["second"]),
                            [float(r[t]) for t in TOOLS]) for r in read_index(folder)[::every]]
        if limit:
            self.items = self.items[:limit]
        aug = [transforms.RandomResizedCrop(224, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
               transforms.RandomHorizontalFlip(),
               transforms.ColorJitter(0.2, 0.2, 0.2, 0.02)] if train else []
        self.tf = transforms.Compose(aug + [transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, y, _, tools = self.items[i]
        with Image.open(path) as im:
            x = self.tf(im.convert("RGB"))
        return (x, y, torch.tensor(tools)) if self.tools else (x, y)

    def labels(self):
        return np.array([it[1] for it in self.items])

    def seconds(self):
        return np.array([it[2] for it in self.items])


class EveryKth(Sampler):
    """Sampler over every k-th second, the offset moves by one each epoch"""

    def __init__(self, seconds, every, seed=42):
        self.seconds, self.every, self.seed, self.epoch = np.asarray(seconds), every, seed, 1

    def set_epoch(self, epoch):
        self.epoch = epoch

    def offset(self):
        return (self.epoch - 1) % self.every

    def __iter__(self):
        idx = np.flatnonzero(self.seconds % self.every == self.offset())
        return iter(np.random.default_rng(self.seed + self.epoch).permutation(idx).tolist())

    def __len__(self):
        return int((self.seconds % self.every == self.offset()).sum())


def loader(ds, batch, shuffle=False, seed=42, workers=4, sampler=None):
    return DataLoader(ds, batch_size=batch, shuffle=shuffle, sampler=sampler, num_workers=workers,
                      generator=torch.Generator().manual_seed(seed), persistent_workers=workers > 0)


def resnet50(pretrained=True, tools=False):
    """ImageNet ResNet-50 with a new last layer: 7 step outputs, plus 7 tool outputs when tools=True"""
    net = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
    net.fc = nn.Linear(net.fc.in_features, len(PHASES) + (len(TOOLS) if tools else 0))
    return net


def class_weights(y):
    """Median-frequency balancing, so short steps like clipping count as much as long ones"""
    counts = np.bincount(y, minlength=len(PHASES)).astype(float)
    freq = counts / counts.sum()
    w = np.zeros(len(PHASES))
    w[counts > 0] = np.median(freq[counts > 0]) / freq[counts > 0]
    return w


def run_epoch(net, batches, loss_fn, dev, opt=None):
    """One pass over the data (trains if an optimiser is given).
    Returns the step loss, accuracy, balanced accuracy and the tool loss (None without tool labels)"""
    n = len(PHASES)
    net.train(opt is not None)
    loss_sum, weight_sum, tool_sum, n_batches, has_tools = 0.0, 0.0, 0.0, 0, False
    hits, counts = np.zeros(n), np.zeros(n)
    with torch.set_grad_enabled(opt is not None):
        for batch in batches:
            x, y = batch[0].to(dev), batch[1].to(dev)
            out = net(x)
            loss = loss_fn(out[:, :n], y)
            w = loss_fn.weight[y].sum()
            total = loss / w
            if len(batch) > 2:
                tool_loss = F.binary_cross_entropy_with_logits(out[:, n:], batch[2].to(dev))
                total = total + tool_loss
                tool_sum += tool_loss.item()
                has_tools = True
            if opt is not None:
                opt.zero_grad(set_to_none=True)
                total.backward()
                opt.step()
            loss_sum += loss.item()
            weight_sum += w.item()
            n_batches += 1
            yc, pc = y.cpu().numpy(), out[:, :n].argmax(1).cpu().numpy()
            hits += np.bincount(yc[pc == yc], minlength=n)
            counts += np.bincount(yc, minlength=n)
    tools = tool_sum / n_batches if has_tools else None
    return loss_sum / weight_sum, hits.sum() / counts.sum(), (hits[counts > 0] / counts[counts > 0]).mean(), tools


@torch.no_grad()
def predict_probs(net, ds, dev, batch=128):
    net.eval()
    return np.concatenate([torch.softmax(net(x.to(dev))[:, :len(PHASES)], 1).cpu().numpy()
                           for x, _ in loader(ds, batch)])


@torch.no_grad()
def features(net, ds, dev, batch=128):
    """2048-d pooled ImageNet features (the network without its last layer)"""
    body = nn.Sequential(*list(net.children())[:-1]).eval()
    return np.concatenate([body(x.to(dev)).flatten(1).cpu().numpy() for x, _ in loader(ds, batch)])


def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def weighted_loss(probs, y, w):
    """Class-weighted cross-entropy (same loss as the fine-tuned network)"""
    p = np.clip(probs[np.arange(len(y)), y], 1e-12, 1)
    return float((w[y] * -np.log(p)).sum() / w[y].sum())


def smooth(probs, window):
    """Centred moving average of per-second probabilities (edges padded with the end values)"""
    half = window // 2
    padded = np.pad(probs, ((half, half), (0, 0)), mode="edge")
    c = np.cumsum(np.vstack([np.zeros((1, probs.shape[1])), padded]), 0)
    return (c[window:] - c[:-window]) / window


def runs(steps):
    """Contiguous runs of the same step as [step, start, end) in seconds"""
    out = []
    for i, s in enumerate(steps):
        if out and out[-1][0] == s:
            out[-1][2] = i + 1
        else:
            out.append([int(s), i, i + 1])
    return out


def timeline(probs, window=31, min_len=15):
    """Per-second probabilities -> step segments. Smooth, take the argmax each second,
    then merge runs shorter than min_len into the longer neighbour"""
    segs = runs(smooth(probs, window).argmax(1))
    while len(segs) > 1:
        i = min(range(len(segs)), key=lambda j: segs[j][2] - segs[j][1])
        if segs[i][2] - segs[i][1] >= min_len:
            break
        prev = segs[i - 1] if i > 0 else None
        nxt = segs[i + 1] if i + 1 < len(segs) else None
        if nxt is None or (prev is not None and prev[2] - prev[1] >= nxt[2] - nxt[1]):
            prev[2] = segs[i][2]
        else:
            nxt[1] = segs[i][1]
        del segs[i]
        merged = [segs[0]]
        for s in segs[1:]:
            if s[0] == merged[-1][0]:
                merged[-1][2] = s[2]
            else:
                merged.append(s)
        segs = merged
    return [{"phase": PHASES[s], "start": float(a), "end": float(b),
             "confidence": round(float(probs[a:b, s].mean()), 3)} for s, a, b in segs]


def check_video(probs, y, segs):
    """Per-second accuracy, recall per step, and whether each segment is right (most of its seconds match)"""
    smoothed = np.zeros(len(y), dtype=int)
    for s in segs:
        smoothed[int(s["start"]):int(s["end"])] = PHASES.index(s["phase"])
    seg_rows = []
    for s in segs:
        truth = np.bincount(y[int(s["start"]):int(s["end"])], minlength=len(PHASES))
        seg_rows.append({**s, "majority": PHASES[truth.argmax()], "correct": PHASES[truth.argmax()] == s["phase"]})
    clip = PHASES.index(CLIP)
    true_clip, pred_clip = y == clip, smoothed == clip
    return {
        "acc_raw": float((probs.argmax(1) == y).mean()),
        "acc_smoothed": float((smoothed == y).mean()),
        "recall": {PHASES[c]: float((smoothed[y == c] == c).mean()) for c in np.unique(y)},
        "segments": seg_rows,
        "clip_found": bool((true_clip & pred_clip).any()),
        "clip_iou": float((true_clip & pred_clip).sum() / max((true_clip | pred_clip).sum(), 1)),
    }
