"""X9: the detector's frame model as an "is the step visible?" check on the S0 notes.
The cutoff is picked on the validation videos (33-40) only

python scripts/detector_check.py scores    # score the frames the writer saw
python scripts/detector_check.py check     # pick the cutoff, then check the S0 notes
add --target packaging or --target cleaning for the X7 steps (test videos only)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from encoder_check import ADD_BACK, SETUPS, check_notes, logit, pick_cutoff  # noqa: E402
from surgnotes.config import load_config, target_outputs  # noqa: E402
from surgnotes.detector import MEAN, STD, get_device, resnet50, softmax  # noqa: E402
from surgnotes.labels import PHASES, TARGETS, video_name  # noqa: E402
from surgnotes.setups import build_setup  # noqa: E402

CKPT = "resnet50_tools_best.pt"
SIZE = 224
TO_TENSOR = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def load_net(cfg, dev):
    net = resnet50(pretrained=False, tools=True)
    net.load_state_dict(torch.load(cfg["paths"]["data"] / "detector" / CKPT, map_location="cpu"))
    return net.to(dev).eval()


def score_col(target):
    pre = "clip" if target == "clipping" else target
    return f"p_{pre}"


@torch.no_grad()
def step_probs(net, files, dev, phase, batch=64):
    """P(step) for each image"""
    i, out = PHASES.index(phase), []
    for j in range(0, len(files), batch):
        x = torch.stack([TO_TENSOR(Image.open(f).convert("RGB").resize((SIZE, SIZE), Image.BICUBIC))
                         for f in files[j:j + batch]])
        out.append(torch.softmax(net(x.to(dev))[:, :len(PHASES)], 1)[:, i].cpu().numpy())
    return np.concatenate(out)


def second_probs(cfg, net, v, phase):
    """P(step) for every second of a video, from the saved features"""
    d = np.load(cfg["paths"]["data"] / "detector" / "features_tools" / f"{video_name(v)}.npz")
    w = net.fc.weight[:len(PHASES)].detach().cpu().numpy()
    b = net.fc.bias[:len(PHASES)].detach().cpu().numpy()
    p = softmax(d["feats"].astype(np.float32) @ w.T + b)[:, PHASES.index(phase)]
    return dict(zip(d["seconds"].tolist(), p))


def frame_log(cfg, v):
    return json.loads((cfg["paths"]["data"] / "frames" / video_name(v) / "frames.json").read_text())


def scores_step(cfg, out_dir, target):
    splits = json.loads((cfg["paths"]["data"] / "splits.json").read_text())
    dev = get_device()
    net = load_net(cfg, dev)
    fps = cfg["frames"]["fps"]
    phase, col = TARGETS[target], score_col(target)
    rows = []
    jobs = [(v, "phase") for v in splits["val"] + splits["test"]]
    if target == "clipping":
        # X7 only has notes on the test videos, so the extra videos and uniform frames are for clipping only
        jobs += [(v, "phase") for v in splits["extra"]] + [(v, "uniform") for v in splits["test"]]
    for v, sample in jobs:
        log = frame_log(cfg, v)[sample]
        p = step_probs(net, [f["file"] for f in log], dev, phase)
        per_second = second_probs(cfg, net, v, phase)
        last = max(per_second)
        for f, pk in zip(log, p):
            rows.append({"video": video_name(v), "split": next(k for k in ("val", "test", "extra") if v in splits[k]), "sample": sample, "k": f["k"],
                         "frame": f["frame"], "phase": f["phase"], col: float(pk),
                         f"{col}_nearest_second": float(per_second[min(round(f["frame"] / fps), last)])})
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "frame_scores.csv", index=False)
    r = np.corrcoef(df[col], df[f"{col}_nearest_second"])[0, 1]
    print(f"{len(df)} frames scored; against the detector's own 1-fps scores of the nearest second: r = {r:.3f}, "
          f"mean absolute difference {np.abs(df[col] - df[f'{col}_nearest_second']).mean():.3f}")
    for split, g in df[df["sample"] == "phase"].groupby("split", sort=False):
        print(f"  {split}: {target} frames told from the rest with AUC {roc_auc_score(g.phase == phase, g[col]):.3f} "
              f"({len(g)} frames, {(g.phase == phase).sum()} {target})")


def top_scores(cfg, scores, videos, setups, sample="phase", target="clipping"):
    """Highest frame score among the frames each setup shows, per video"""
    phase, col = TARGETS[target], score_col(target)
    rows = []
    for v in videos:
        sheet = json.loads((cfg["paths"]["data"] / "fact_sheets" / f"{video_name(v)}.json").read_text())
        log = frame_log(cfg, v)
        p = scores[(scores.video == video_name(v)) & (scores["sample"] == sample)].set_index("k")[col]
        for s in setups:
            shown = build_setup(s, sheet, log, sample, target=target)["frames"]
            ps = p.loc[[f["k"] for f in shown]].to_numpy()
            rows.append({"frames": s, "video": video_name(v), "top": ps.max(), "scores": ps,
                         f"{target}_frames": sum(f["phase"] == phase for f in shown)})
    return pd.DataFrame(rows)


def check_step(cfg, out_dir, target):
    splits = json.loads((cfg["paths"]["data"] / "splits.json").read_text())
    scores = pd.read_csv(out_dir / "frame_scores.csv")

    val = top_scores(cfg, scores, splits["val"], ["A", "B"], target=target)
    cut, acc = pick_cutoff(val.top, val.frames == "A")
    val["visible"] = logit(val.top) > cut
    val.drop(columns="scores").to_csv(out_dir / "validation_videos.csv", index=False)
    full, gone = val[val.frames == "A"], val[val.frames == "B"]
    info = {"model": CKPT, "cutoff_logit": cut, "cutoff_p": float(1 / (1 + np.exp(-cut))),
            "val_balanced_accuracy": acc, "val_full_called_visible": int(full.visible.sum()),
            "val_cut_called_visible": int(gone.visible.sum()), "val_videos": len(full)}
    (out_dir / "cutoff.json").write_text(json.dumps(info, indent=1))
    print(f"cutoff p > {info['cutoff_p']:.4f} (logit {cut:.2f}) on the highest frame score, from validation videos "
          f"33-40: full videos called visible {info['val_full_called_visible']}/{len(full)}, {target}-cut videos "
          f"{info['val_cut_called_visible']}/{len(gone)}, balanced accuracy {acc:.3f}")

    add_back = ADD_BACK if target == "clipping" else []
    vids = top_scores(cfg, scores, splits["test"], ["A", "B"] + add_back, target=target)
    vids["visible"] = logit(vids.top) > cut
    vids["frames_over_cutoff"] = [int((logit(ps) > cut).sum()) for ps in vids.scores]
    vids.drop(columns="scores").to_csv(out_dir / "study_videos.csv", index=False)
    for s in ["A", "B"] + add_back:
        g = vids[vids.frames == s]
        print(f"  {s} frames ({g[f'{target}_frames'].mean():.1f} {target} on average): called visible "
              f"{g.visible.sum()}/{len(g)}")
    check_notes(cfg, vids, out_dir, f"detector check (cutoff p > {info['cutoff_p']:.4f})", setups=SETUPS + add_back,
                target=target)
    if target != "clipping":
        return

    # extra videos: only B and D notes (same frames)
    ext = top_scores(cfg, scores, splits["extra"], ["B"])
    ext["visible"] = logit(ext.top) > cut
    ext.drop(columns="scores").to_csv(out_dir / "extra_videos.csv", index=False)
    print(f"\nextra videos, B frames: called visible {ext.visible.sum()}/{len(ext)}")
    check_notes(cfg, ext, out_dir, "detector check on the extra videos", split="extra", setups=["B", "D"],
                suffix="_extra")

    # uniform samples (picked without the labels)
    uni = top_scores(cfg, scores, splits["test"], ["A"], sample="uniform")
    uni["frames"], uni["visible"] = "A-uniform", logit(uni.top) > cut
    uni.drop(columns="scores").to_csv(out_dir / "uniform_videos.csv", index=False)
    print(f"\nuniform frames ({uni.clipping_frames.mean():.1f} clipping on average): called visible "
          f"{uni.visible.sum()}/{len(uni)}")
    check_notes(cfg, uni, out_dir, "detector check on uniformly sampled frames", setups=["A-uniform", "C-uniform"],
                suffix="_uniform")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["scores", "check"])
    ap.add_argument("--target", default="clipping", choices=list(TARGETS), help="the step setups B, C and D hide")
    args = ap.parse_args()
    cfg = load_config()
    out_dir = target_outputs(cfg, args.target) / "detector_check"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.step == "scores":
        scores_step(cfg, out_dir, args.target)
    else:
        check_step(cfg, out_dir, args.target)


if __name__ == "__main__":
    main()
