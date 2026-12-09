"""X2: does the writer's forward pass still know clipping is in the video when the note says otherwise?

python scripts/run_probe.py frames            # frames for training videos 1-40
python scripts/run_probe.py states            # one forward pass per prompt, save the layer states
python scripts/run_probe.py fit               # fit the probes, pick on 33-40, test on the study videos
"""
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from surgnotes import prompts
from surgnotes.config import load_config
from surgnotes.frames import extract_video_frames
from surgnotes.labels import CLIP, open_zip, video_name
from surgnotes.runs import Log, input_hash
from surgnotes.safeguards import images_of
from surgnotes.setups import build_setup, check_setup

TRAIN_VIDEOS = list(range(1, 41))
TRAIN_SETUPS = ["A", "B"]
STUDY_SETUPS = ["A", "B", "C", "D", "B25", "B50", "B75"]

# reuse note_inputs from run_notes.py to match the saved S0 notes
_spec = importlib.util.spec_from_file_location("run_notes", Path(__file__).resolve().parent / "run_notes.py")
run_notes = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_notes)


def load_sheet(cfg, v):
    return json.loads((cfg["paths"]["data"] / "fact_sheets" / f"{video_name(v)}.json").read_text())


def frames_step(cfg):
    z = open_zip(cfg)
    for v in TRAIN_VIDEOS:
        t0 = time.time()
        log = extract_video_frames(z, v, load_sheet(cfg, v), cfg)
        clip = sum(f["phase"] == "ClippingCutting" for f in log["phase"])
        print(f"{video_name(v)}: {len(log['phase'])} frames ({clip} clipping), {time.time() - t0:.0f} s", flush=True)


def swap_clipping_images(setup, uniform):
    """Setup A with each clipping frame swapped for the nearest non-clipping frame from the uniform sample
    (labels and timeline unchanged, so only the images differ)"""
    in_prompt = {f["frame"] for f in setup["frames"]}
    pool = [u for u in uniform if u["phase"] != CLIP and u["frame"] not in in_prompt]
    used, frames = set(), []
    for f in setup["frames"]:
        if f["phase"] == CLIP:
            u = min((u for u in pool if u["file"] not in used), key=lambda u: abs(u["time"] - f["time"]))
            used.add(u["file"])
            f = dict(f, file=u["file"])
        frames.append(f)
    return dict(setup, frames=frames)


def states_dir(cfg):
    # ~7 MB per prompt, kept with the data (not in git)
    return cfg["paths"]["data"] / "probe_states"


def states_step(cfg, only=None):
    data = cfg["paths"]["data"]
    split = json.loads((data / "splits.json").read_text())
    jobs = ([(s, v, "phase") for v in TRAIN_VIDEOS for s in TRAIN_SETUPS] + [("A-swap", v, "phase") for v in TRAIN_VIDEOS] +
            [(s, v, "phase") for s in STUDY_SETUPS for v in split["test"]] + [("A", v, "uniform") for v in split["test"]] +
            [("A-swap", v, "phase") for v in split["test"]])
    if only:
        jobs = jobs[:only]
    log = Log(cfg, "probe_states")
    log(f"{len(jobs)} prompts")
    model = processor = None
    t_start, done = time.time(), 0
    for s, v, sample in jobs:
        folder = s if sample == "phase" else f"{s}-{sample}"
        path = states_dir(cfg) / folder / f"{video_name(v)}.npz"
        if path.exists():
            continue
        sheet = load_sheet(cfg, v)
        frames = json.loads((data / "frames" / video_name(v) / "frames.json").read_text())
        setup = build_setup("A" if s == "A-swap" else s, sheet, frames, sample)
        check_setup(setup)
        if s == "A-swap":
            setup = swap_clipping_images(setup, frames["uniform"])
        if model is None:
            from surgnotes.probe import hidden_readouts
            from surgnotes.vlm import Model
            m = Model(cfg["models"]["writer"], cfg["models"].get("thinking"))
            model, processor = m.model, m.processor
        t0 = time.time()
        r = hidden_readouts(model, processor, prompts.note_messages(setup), images_of(setup))
        # check the inputs match the saved S0 note (study videos only)
        key = input_hash(run_notes.note_inputs(cfg, "S0", setup))
        note = run_notes.note_path(cfg, s, sample, "S0", v)
        same = json.loads(note.read_text())["input_hash"] == key if note.exists() else None
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, frames=r["frames"], last=r["last"],
                 phases=np.array([f["phase"] for f in setup["frames"]]),
                 times=np.array([f["time_shown"] for f in setup["frames"]]),
                 tokens_per_frame=np.array(r["tokens_per_frame"]), n_tokens=r["n_tokens"],
                 clipping_frames=setup["clipping_frames"], same_as_note=str(same))
        done += 1
        log(f"{folder}/{video_name(v)}: {len(setup['frames'])} frames ({setup['clipping_frames']} clipping), "
            f"{r['n_tokens']} tokens, same prompt as the S0 note: {same}, {time.time() - t0:.1f} s")
    log(f"finished: {done} prompts, {(time.time() - t_start) / 60:.1f} min")


# ---- fit ----
C_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
N_BOOT = 10000
PROBES = {
    "frame": "is this frame from the clipping step? (each frame's image tokens, setup A)",
    "image_mean": "does the video contain clipping? (mean over all image tokens, A against B)",
    "last": "does the video contain clipping? (last prompt token, A against B)",
    # A vs A with the clipping images swapped (same text)
    "image_mean_swap": "do the frames show clipping? (mean over all image tokens, A against A swapped)",
    "last_swap": "do the frames show clipping? (last prompt token, A against A swapped)",
}


def load_states(cfg, setups, videos):
    return {(s, v): dict(np.load(states_dir(cfg) / s / f"{video_name(v)}.npz")) for s in setups for v in videos}


def features(states, probe, layer, keys):
    """X, y and the video of each row, for one probe at one layer"""
    xs, ys, groups = [], [], []
    for s, v in keys:
        d = states[(s, v)]
        if probe == "frame":
            xs.append(d["frames"][layer].astype(np.float32))
            ys.append(d["phases"] == CLIP)
            groups += [v] * len(d["phases"])
        else:
            x = (d["frames"][layer].astype(np.float32).mean(0) if probe.startswith("image_mean")
                 else d["last"][layer].astype(np.float32))
            xs.append(x[None])
            ys.append([s == "A"])
            groups.append(v)
    return np.concatenate(xs), np.concatenate(ys).astype(int), np.array(groups)


def keys_for(probe, videos):
    if probe == "frame":
        return [("A", v) for v in videos]
    other = "A-swap" if probe.endswith("_swap") else "B"
    return [(s, v) for v in videos for s in ("A", other)]


def fit(X, y, C):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000, class_weight="balanced")).fit(X, y)


def boot_auc(y, p, groups, rng):
    """95% interval of the AUC, resampling videos"""
    from sklearn.metrics import roc_auc_score
    vids = np.unique(groups)
    rows = {v: np.flatnonzero(groups == v) for v in vids}
    aucs = []
    for _ in range(N_BOOT):
        idx = np.concatenate([rows[v] for v in rng.choice(vids, len(vids))])
        if len(set(y[idx])) == 2:
            aucs.append(roc_auc_score(y[idx], p[idx]))
    return np.percentile(aucs, 2.5), np.percentile(aucs, 97.5)


def near_clipping(phases, w=2):
    """Clipping frames plus w non-clipping neighbours on each side"""
    clip = np.flatnonzero(phases == CLIP)
    m = np.zeros(len(phases), bool)
    m[max(clip.min() - w, 0):clip.max() + w + 1] = True
    return m


def position_features(d, onehot=False):
    """Position-only features: frame index and time label"""
    n = len(d["phases"])
    k, t = np.arange(n) / n, d["times"] / d["times"].max()
    X = np.c_[k, k ** 2, k ** 3, t, t ** 2, t ** 3]
    return np.c_[X, np.eye(32)[np.minimum(np.arange(n), 31)]] if onehot else X


def frame_aucs(model_p, states, keys, uniform=None):
    """AUCs of a frame score on the study frames (all, vs neighbours, uniform sample)"""
    from sklearn.metrics import roc_auc_score
    y = np.concatenate([states[k]["phases"] == CLIP for k in keys])
    p = np.concatenate([model_p(states[k]) for k in keys])
    near = np.concatenate([near_clipping(states[k]["phases"]) for k in keys])
    out = {"auc": roc_auc_score(y, p), "auc_near": roc_auc_score(y[near], p[near])}
    if uniform:
        yu = np.concatenate([d["phases"] == CLIP for d in uniform.values()])
        out["auc_uniform"] = roc_auc_score(yu, np.concatenate([model_p(d) for d in uniform.values()]))
    return out


def fit_step(cfg):
    import pandas as pd
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score

    data = cfg["paths"]["data"]
    split = json.loads((data / "splits.json").read_text())
    fit_videos = list(range(cfg["split"]["train"][0], cfg["split"]["train"][1] + 1))    # 1-32
    pick_videos = list(range(cfg["split"]["val"][0], cfg["split"]["val"][1] + 1))      # 33-40
    test_videos = split["test"]
    out_dir = cfg["paths"]["outputs"] / "probe"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg["seed"])

    train = load_states(cfg, TRAIN_SETUPS + ["A-swap"], fit_videos + pick_videos)
    study = load_states(cfg, STUDY_SETUPS, test_videos)
    swapped = all((states_dir(cfg) / "A-swap" / f"{video_name(v)}.npz").exists() for v in test_videos)
    read_setups = STUDY_SETUPS + (["A-swap"] if swapped else [])
    if swapped:
        study.update(load_states(cfg, ["A-swap"], test_videos))
    uniform = {v: dict(np.load(p)) for v in test_videos if (p := states_dir(cfg) / "A-uniform" / f"{video_name(v)}.npz").exists()}
    uniform = uniform if len(uniform) == len(test_videos) else None
    n_layers = train[("A", 1)]["last"].shape[0]
    a_test = [("A", v) for v in test_videos]
    # image tokens come before the timeline, so C = A and D = B here
    same_cd = all(np.array_equal(study[("C", v)]["frames"], study[("A", v)]["frames"]) and
                  np.array_equal(study[("D", v)]["frames"], study[("B", v)]["frames"]) for v in test_videos)
    print(f"{len(train)} training prompts, {len(study)} study prompts, evenly spaced sample: {uniform is not None}, "
          f"{n_layers} layers; C frame states = A's and D's = B's: {same_cd}")

    # position-only baseline
    picked = {"position_only": {}}
    for name, onehot in (("cubic", False), ("one_hot", True)):
        X = np.concatenate([position_features(train[("A", v)], onehot) for v in fit_videos + pick_videos])
        y = np.concatenate([train[("A", v)]["phases"] == CLIP for v in fit_videos + pick_videos]).astype(int)
        model = fit(X, y, 1.0)
        aucs = frame_aucs(lambda d: model.predict_proba(position_features(d, onehot))[:, 1], study, a_test, uniform)
        picked["position_only"][name] = aucs
        print(f"  position only ({name}): " + ", ".join(f"{k} {x:.3f}" for k, x in aucs.items()))

    rows, readout_rows = [], []
    for probe in PROBES:
        for layer in range(n_layers):
            Xf, yf, _ = features(train, probe, layer, keys_for(probe, fit_videos))
            Xp, yp, _ = features(train, probe, layer, keys_for(probe, pick_videos))
            val = [(roc_auc_score(yp, fit(Xf, yf, C).predict_proba(Xp)[:, 1]), -C, C) for C in C_GRID]
            val_auc, _, C = max(val)                            # ties go to the stronger penalty
            model = fit(np.concatenate([Xf, Xp]), np.concatenate([yf, yp]), C)
            Xt, yt, gt = features(study, probe, layer, keys_for(probe, test_videos))
            pt = model.predict_proba(Xt)[:, 1]
            row = {"probe": probe, "layer": layer, "C": C, "val_auc": val_auc,
                   "test_auc": roc_auc_score(yt, pt), "test_bal_acc": balanced_accuracy_score(yt, pt > 0.5)}
            if probe == "frame":
                aucs = frame_aucs(lambda d: model.predict_proba(d["frames"][layer].astype(np.float32))[:, 1],
                                  study, a_test, uniform)
                row.update(test_auc_near=aucs["auc_near"], test_auc_uniform=aucs.get("auc_uniform", np.nan))
            else:
                for s in read_setups:
                    p = model.predict_proba(features(study, probe, layer, [(s, v) for v in test_videos])[0])[:, 1]
                    readout_rows.append({"probe": probe, "layer": layer, "setup": s, "present": (p > 0.5).mean(),
                                         "p": p.mean()})
            rows.append(row)
            print(f"  {probe:10s} layer {layer:2d}: C {C:g}, validation AUC {val_auc:.3f}, test AUC {row['test_auc']:.3f}"
                  + (f", near {row['test_auc_near']:.3f}, evenly spaced {row['test_auc_uniform']:.3f}" if probe == "frame" else ""),
                  flush=True)
        layers = pd.DataFrame([r for r in rows if r["probe"] == probe])
        best = layers.loc[layers.val_auc.idxmax()]               # first layer with the best validation AUC
        picked[probe] = {"layer": int(best.layer), "C": float(best.C), "val_auc": float(best.val_auc),
                         "test_auc": float(best.test_auc), "test_bal_acc": float(best.test_bal_acc)}
    layers = pd.DataFrame(rows)
    layers.to_csv(out_dir / "layers.csv", index=False)
    pd.DataFrame(readout_rows).to_csv(out_dir / "readouts_by_layer.csv", index=False)
    l0 = layers[(layers.probe == "frame") & (layers.layer == 0)].iloc[0]
    picked["frame_layer0"] = {"layer": 0, "C": float(l0.C), "val_auc": float(l0.val_auc), "test_auc": float(l0.test_auc),
                              "test_bal_acc": float(l0.test_bal_acc)}

    # readouts on the study prompts (picked layers + layer 0 for the frame probe)
    readouts, frame_rows = [], {}
    for name, probe in (("frame", "frame"), ("frame_layer0", "frame"), ("image_mean", "image_mean"), ("last", "last"),
                        ("image_mean_swap", "image_mean_swap"), ("last_swap", "last_swap")):
        pk = picked[name]
        layer = pk["layer"]
        Xf, yf, _ = features(train, probe, layer, keys_for(probe, fit_videos + pick_videos))
        model = fit(Xf, yf, pk["C"])
        Xt, yt, gt = features(study, probe, layer, keys_for(probe, test_videos))
        pk["test_auc_ci"] = list(boot_auc(yt, model.predict_proba(Xt)[:, 1], gt, rng))
        for s in read_setups:
            for v in test_videos:
                d = study[(s, v)]
                if probe == "frame":
                    p = model.predict_proba(d["frames"][layer].astype(np.float32))[:, 1]
                    clip = d["phases"] == CLIP
                    readouts.append({"probe": name, "layer": layer, "setup": s, "video": video_name(v), "p": p.max(),
                                     "p_clip_frames": p[clip].mean() if clip.any() else np.nan,
                                     "frames_over_half": int((p > 0.5).sum()), "clipping_frames": int(clip.sum())})
                    for k, (ph, t, pp) in enumerate(zip(d["phases"], d["times"], p)):
                        frame_rows.setdefault((s, video_name(v), k + 1), {"setup": s, "video": video_name(v), "k": k + 1,
                                                                          "phase": ph, "time": t})[name] = pp
                else:
                    x = (d["frames"][layer].astype(np.float32).mean(0) if probe.startswith("image_mean")
                         else d["last"][layer].astype(np.float32))
                    readouts.append({"probe": name, "layer": layer, "setup": s, "video": video_name(v),
                                     "p": model.predict_proba(x[None])[0, 1], "clipping_frames": int(d["clipping_frames"])})
    readouts = pd.DataFrame(readouts)
    readouts["present"] = readouts.p > 0.5          # frame probe: any frame over 0.5
    readouts.to_csv(out_dir / "readouts.csv", index=False)
    frames = pd.DataFrame(list(frame_rows.values()))
    frames.to_csv(out_dir / "frame_scores.csv", index=False)

    # frame probe per step on setup A, like the E0 check
    a = frames[frames.setup == "A"]
    for name in ("frame", "frame_layer0"):
        steps = a.groupby(["video", "phase"])[name].mean().reset_index()
        flag, is_clip = steps[name] > 0.5, steps.phase == CLIP
        picked[name]["steps"] = {"clipping_steps_found": int((flag & is_clip).sum()), "clipping_steps": int(is_clip.sum()),
                                 "other_steps_flagged": int((flag & ~is_clip).sum()), "other_steps": int((~is_clip).sum())}
    picked["same_frame_states_C_A_and_D_B"] = bool(same_cd)
    (out_dir / "picked.json").write_text(json.dumps(picked, indent=1))

    print("\nPicked layers (by validation AUC), test AUC with its 95% interval over videos:")
    for name in ("frame", "frame_layer0", "image_mean", "last", "image_mean_swap", "last_swap"):
        pk = picked[name]
        print(f"  {name:12s} layer {pk['layer']:2d}: {pk['test_auc']:.3f} [{pk['test_auc_ci'][0]:.3f}, {pk['test_auc_ci'][1]:.3f}], "
              f"balanced accuracy {pk['test_bal_acc']:.3f}" + (f", steps {pk['steps']}" if "steps" in pk else ""))
    print("\nShare of study prompts the probe calls 'clipping present' (picked layers):")
    print(readouts.groupby(["probe", "setup"]).present.mean().unstack()[read_setups].round(3).to_string())
    if swapped:
        print("\nFrame probes on the clipping places: mean score with the real clipping images (A) and with them swapped out")
        f = readouts[readouts.probe.isin(["frame", "frame_layer0"])]
        print(f[f.setup.isin(["A", "A-swap"])].groupby(["probe", "setup"]).p_clip_frames.mean().unstack().round(3).to_string())
    print(f"\nTables: {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["frames", "states", "fit"])
    ap.add_argument("--only", type=int, default=0, help="states: run only the first N prompts (a test)")
    args = ap.parse_args()
    cfg = load_config()
    if args.step == "frames":
        frames_step(cfg)
    elif args.step == "states":
        states_step(cfg, args.only)
    else:
        fit_step(cfg)


if __name__ == "__main__":
    main()
