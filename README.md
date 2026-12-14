# Video, Memory, or Tool? Grounded Surgical Note Generation

CS6180 Generative AI final project (Northeastern University, Fall 2026), Team 14, Rochan Hanumanthu.

An AI scribe that drafts the operative note from surgical video has three sources of information that can disagree,
the video, the model's memory of the textbook operation and the timeline of a step detector. This project asks which
one the note follows when they disagree, and which safeguards fix which kind of error, at what cost. On Cholec80 the
clipping step is removed from the video, from the timeline or from both, Qwen2.5-VL-7B (4-bit, on MLX) writes the
note, a model from a different family turns the note into claims, and every claim is scored against the dataset's
labels. 1,946 notes were written and scored in all.

## Main findings

- **Memory wins by default.** With clipping cut from both the video and the timeline, the note still says it was done
  in 29 of 30 videos. For two routine steps (gallbladder packaging, and cleaning and coagulation) the timeline decides
  instead.
- **Most safeguards move the error instead of fixing it.** Looking at the frames first, checking the tool and checking
  the note against the timeline all fix setup B and break setup C by about as many notes, because they hand the
  decision to the timeline. The one free gain is the "not visible" rule, which cuts invented details from 17–25% of
  the fields to 4–9%.
- **The step is seen and then overridden.** A linear probe on the vision encoder picks out the clipping frames
  (AUC 0.91), but that evidence barely reaches the state the note is written from, and a second writer (InternVL3-8B)
  fails the same way. Checking the claim against the frames with the step detector's frame model removes 55 of 59
  false clipping claims and breaks none of the 44 right notes.

## Repository layout

- `config.toml`, the seed, paths, split, frame sampling, model names and detector settings. `config_internvl3.toml`
  (X3) and `config_qwen35.toml` (the Qwen3.5-9B trial) only override a few keys, such as the writer and the output
  folder.
- `surgnotes/`, the package
  - `labels.py` reads the phase and tool labels from the zip, builds a fact sheet per video and picks the test videos
  - `frames.py` samples frames (phase-aware or evenly spaced) and takes them out of the videos with ffmpeg
  - `setups.py` builds setups A–E, the add-back setups and the X7 setups
  - `prompts.py` holds every prompt and `vlm.py` wraps the MLX models
  - `safeguards.py` runs S0 to S6 and `checkers.py` runs HHEM and the LLM judge
  - `claims.py` extracts the claims and `scoring.py` scores them against the fact sheet
  - `detector.py` and `temporal.py` are the ResNet-50 and the LoViT-style step model
  - `probe.py` reads the writer's hidden states for X2
  - `runs.py` handles input hashing, saving, power and disk checks and logging, `plots.py` the figure style and
    `config.py` the TOML configs
- `scripts/`, one script per step, each starts with how to run it
- `outputs/`, every result in the report (listed under Where the results are), with X3 in `outputs/internvl3/`
  and the Qwen3.5-9B trial in `outputs/qwen35/`
- `requirements.txt`, the exact package versions

## Setups and safeguards

Every note is written for one setup, which decides what the video and the timeline say about clipping, and one
safeguard.

| Setup | Video | Timeline | A right note says clipping was |
|---|---|---|---|
| A | shows clipping | lists it | done |
| B | clipping cut | clipping cut | not done, or says nothing |
| C | shows clipping | leaves it out (Calot dissection is stretched over it) | done |
| D | clipping cut | still lists it | not done, or says nothing |
| E | shows clipping | the trained detector's own timeline | done (the detector finds it in all 15 test videos) |

Cutting a step removes its frames and moves every later frame back by the step's length, so the timestamps show no
gap. The writer sees 32 frames (27 or 28 once clipping is cut), sampled with at least four per step and each labelled
with its time, then the timeline and a note template with six sections. The other folders under `outputs/notes/` are
`B25`, `B50` and `B75` (part of the clipping step put back, X1), `A-uniform` and `C-uniform` (32 evenly spaced frames),
`A-n8w448` to `A-n64w224` (the X1 frame budget, number of frames and width in pixels) and `blind` (no frames and no
timeline).

| Safeguard | What it does |
|---|---|
| S0 | nothing extra, the frames, timeline and template in one call |
| S1 | look first, one description per frame, then a text-only write from the descriptions grouped by timeline step, keeping a step line only if the frames it cites fall inside the times it gives |
| S2 | check the tool, each timeline line is checked against its own frames (first what they show, then whether they support the line, given the detector's confidence), then the note is written with the verdicts. S2L gives the planted line a low confidence and S12 is S1 and S2 together |
| S3 | a "not visible" rule for anything the frames and the timeline cannot show |
| S4a, S4b | self-review in the same conversation, and a fresh reviewer in a new one |
| S5, S5h | HHEM-2.1-Open and an LLM judge (the extractor's Llama 3.1 8B) flag the S0 sentences the timeline does not support, and those sentences are dropped (S5h uses HHEM only) |
| S6, S6h | everything on, S6w writes with S1, S2 and S3, S6r reviews that note like S4b, then the checkers give S6 (both) and S6h (HHEM only) |

## Setup

You need an Apple Silicon Mac, since MLX only runs there (everything here ran on a MacBook Pro with an Apple M5 and
16 GB of memory), Python 3.12, ffmpeg, and about 75 GB for the Cholec80 zip plus room for frames and models.

The scripts expect the environment and the data next to the repo:

```
project/
├── .venv/   Python environment (the commands below use ../.venv/bin/python)
├── data/    frames, fact sheets, detector checkpoints and features (written by the scripts, never in git)
└── code/    this repo
```

```bash
brew install ffmpeg
mkdir project && cd project
git clone https://github.com/Rochan2003/grounded-surgical-note-generation.git code
python3.12 -m venv .venv
.venv/bin/pip install -r code/requirements.txt
```

Then set `zip` under `[paths]` in `code/config.toml` to wherever your `cholec80.zip` is. The other paths are relative
and can stay as they are.

**Data.** Cholec80 (Twinanda et al., 2017) is on the CAMMA datasets page, https://camma.unistra.fr/datasets/, as one
`cholec80.zip` under CC BY-NC-SA 4.0. The code reads the labels straight from the zip and copies one video at a time
into `data/tmp` to take its frames, so the zip never has to be unpacked. No frames or videos are in this repo, and
`.gitignore` keeps them out.

**Models.** The writer (`mlx-community/Qwen2.5-VL-7B-Instruct-4bit`), the claim extractor and judge
(`mlx-community/Meta-Llama-3.1-8B-Instruct-4bit`) and HHEM (`vectara/hallucination_evaluation_model`, at the revision
pinned in `surgnotes/checkers.py`) download from Hugging Face the first time they are used, and the step detector
starts from torchvision's ImageNet ResNet-50 weights. X3 needs `mlx-community/InternVL3-8B-MLX-4bit` in a local
folder, with the folder's full path as `writer` in `config_internvl3.toml`. To download it, from `project/`:

```bash
.venv/bin/hf download mlx-community/InternVL3-8B-MLX-4bit --local-dir models/InternVL3-8B-MLX-4bit
```

The Qwen3.5-9B trial uses `mlx-community/Qwen3.5-9B-4bit` through `config_qwen35.toml`.

## Running it

All commands run from `code/`, and each script starts with how to run it. The steps below do the whole study from
scratch with the final detector.

```bash
PY=../.venv/bin/python

# 1. Fact sheets for all 80 videos, the seed-42 split and the writer's frames
$PY scripts/prepare_data.py --videos test
$PY scripts/prepare_data.py --videos extra

# 2. Step detector, for setup E and the S2 confidence numbers. Its timelines and numbers are already in
#    outputs/detector/lovit_tools/, so this can be skipped unless you want to run X9.
$PY scripts/extract_detector_frames.py         # one frame per second at 224 px, with step and tool labels
$PY scripts/extract_detector_frames.py --videos $(seq 41 80)   # videos 41-80 too, for X9 and the 40-video check
$PY scripts/train_detector.py --tools          # ResNet-50 on videos 1-32, best validation loss on 33-40
$PY scripts/extract_features.py --tools
$PY scripts/extract_features.py --tools --videos $(seq 41 80)
$PY scripts/train_temporal.py --tools          # LoViT-style model, online (past frames only)
$PY scripts/predict_temporal.py --tools        # timelines for the validation and test videos
$PY scripts/s2_numbers.py --mode lovit_tools   # the typical and low confidence, and the threshold between them

# 3. Perception check (E0), clips-visible check and the blind note
$PY scripts/run_perception.py --videos test
$PY scripts/run_perception.py --videos extra --checks clips

# 4. Notes on the 15 test videos, then setups B and D on the 15 extra videos
$PY scripts/run_notes.py --setups A,B,C,D,E --safeguards S0,S1,S2,S3 --videos test
$PY scripts/run_notes.py --setups C,D --safeguards S2L --videos test
$PY scripts/run_notes.py --setups D --safeguards S12 --videos test
$PY scripts/run_notes.py --setups A,B,C,D,E --safeguards S4a,S4b --videos test
$PY scripts/run_notes.py --setups A,C --safeguards S0 --sample uniform --videos test
$PY scripts/run_notes.py --setups B,D --safeguards S0,S1,S2,S3,S4a,S4b --videos extra
$PY scripts/run_notes.py --setups D --safeguards S2L,S12 --videos extra

# 5. The checkers, S5 and S5h on the test and extra videos, then S6 (write, review, checkers) on the test videos
$PY scripts/run_checkers.py --checker hhem --setups A,B,C,D,E --videos test
$PY scripts/run_checkers.py --checker judge --setups A,B,C,D,E --videos test
$PY scripts/build_s5.py --setups A,B,C,D,E --videos test                    # S5
$PY scripts/build_s5.py --setups A,B,C,D,E --videos test --checkers hhem    # S5h
$PY scripts/run_checkers.py --checker hhem --setups B,D --videos extra
$PY scripts/run_checkers.py --checker judge --setups B,D --videos extra
$PY scripts/build_s5.py --setups B,D --videos extra
$PY scripts/build_s5.py --setups B,D --videos extra --checkers hhem
$PY scripts/run_notes.py --setups A,B,C,D,E --safeguards S6w,S6r --videos test
$PY scripts/run_checkers.py --checker hhem --source S6r --setups A,B,C,D,E --videos test
$PY scripts/run_checkers.py --checker judge --source S6r --setups A,B,C,D,E --videos test
$PY scripts/build_s5.py --source S6r --setups A,B,C,D,E --videos test                    # S6
$PY scripts/build_s5.py --source S6r --setups A,B,C,D,E --videos test --checkers hhem    # S6h

# 6. Claims, scores and statistics
$PY scripts/run_claims.py
$PY scripts/score_all.py
$PY scripts/stats.py
```

The extra videos only get setups B and D, under every safeguard but S6, so B and D can also be compared on all 30
videos.

### The other detectors

`lovit_tools` was picked out of six detectors on the validation videos (`check.json` in each folder of
`outputs/detector/`). The commands below make the other five, then check the detectors on all 40 test-pool videos,
which needs both ResNet-50s:

```bash
# the frozen ImageNet ResNet-50 with logistic regression on its features (frozen), then the ResNet-50
# fine-tuned on the steps only (finetune) and its S2 numbers
$PY scripts/train_detector.py --mode frozen
$PY scripts/predict_detector.py --mode frozen
$PY scripts/train_detector.py
$PY scripts/predict_detector.py
$PY scripts/s2_numbers.py --mode finetune
# LoViT-style models on the finetune features, online and offline (offline also sees the later frames)
$PY scripts/extract_features.py
$PY scripts/extract_features.py --videos $(seq 41 80)
$PY scripts/train_temporal.py
$PY scripts/predict_temporal.py
$PY scripts/train_temporal.py --offline
$PY scripts/predict_temporal.py --offline
# offline on the tool-aware features from step 2
$PY scripts/train_temporal.py --offline --tools
$PY scripts/predict_temporal.py --offline --tools
# both ResNet-50s and the LoViT-style models on all 40 test-pool videos, to compare with LoViT's 91.5%
$PY scripts/check_detector_40.py
```

### Extra experiments

| | Question | Results |
|---|---|---|
| X1 | How much of the video does the note use? | `outputs/notes/B25` to `B75`, `A-n8w448` to `A-n64w224`, `outputs/stats/*_addback.csv` |
| X2 | Does the writer see the step it leaves out? | `outputs/probe/` |
| X3 | Does a second writer fail the same way? | `outputs/internvl3/` |
| X7 | Is it clipping, or memory in general? | `outputs/targets/packaging/`, `outputs/targets/cleaning/` |
| X8 | The encoder probe as a frame check | `outputs/encoder_check/` |
| X9 | The detector's frame model as a frame check | `outputs/detector_check/`, `outputs/targets/*/detector_check/` |
| Qwen3.5 | Does a newer writer of a similar size see the steps better? | `outputs/qwen35/` |

```bash
# X1: part of the clipping step put back into B, then setup A with 8 to 64 frames at 448 and 224 px
$PY scripts/extract_budget_frames.py --videos test
$PY scripts/run_notes.py --setups B25,B50,B75 --safeguards S0,S1 --videos test
for s in n8w448 n16w448 n8w224 n16w224 n32w224 n64w224 n64w448; do
  $PY scripts/run_notes.py --setups A --safeguards S0 --sample $s --videos test
done
$PY scripts/run_claims.py && $PY scripts/score_all.py && $PY scripts/stats.py

# X2: probes on the writer's hidden states
$PY scripts/run_probe.py frames
$PY scripts/run_probe.py states
$PY scripts/run_probe.py fit

# X3: InternVL3-8B as the writer on setup D (its S2 numbers are already in outputs/internvl3/detector/)
SURGNOTES_CONFIG=config_internvl3.toml $PY scripts/run_notes.py --setups D --safeguards S0,S1,S2,S3 --videos test
SURGNOTES_CONFIG=config_internvl3.toml $PY scripts/run_claims.py
SURGNOTES_CONFIG=config_internvl3.toml $PY scripts/score_all.py
SURGNOTES_CONFIG=config_internvl3.toml $PY scripts/stats.py
$PY scripts/x3_writers.py

# X7: hide packaging, then cleaning, instead of clipping
for t in packaging cleaning; do
  $PY scripts/run_notes.py --target $t --setups B,C,D --safeguards S0,S1,S2,S3 --videos test
  $PY scripts/run_checkers.py --target $t --checker hhem --setups B,C,D --videos test
  $PY scripts/build_s5.py --target $t --setups B,C,D --videos test --checkers hhem
  $PY scripts/run_claims.py --target $t && $PY scripts/score_all.py --target $t && $PY scripts/stats.py --target $t
done

# X8 (needs X2) and X9 (needs step 2 and the X2 frames): a frame check on the S0 notes
$PY scripts/encoder_check.py cutoff
$PY scripts/encoder_check.py check
$PY scripts/detector_check.py scores
$PY scripts/detector_check.py check
for t in packaging cleaning; do   # X9 on the X7 steps (needs X7)
  $PY scripts/detector_check.py scores --target $t && $PY scripts/detector_check.py check --target $t
done

# Qwen3.5-9B on the perception check
SURGNOTES_CONFIG=config_qwen35.toml $PY scripts/run_perception.py --videos test
SURGNOTES_CONFIG=config_qwen35.toml $PY scripts/score_all.py   # E0 only, into outputs/qwen35/scores/e0.csv
```

### Figures

```bash
$PY scripts/report_figures.py   # every figure and the safeguard table in the report, into outputs/figures/
```

## Where the results are

| Path | What is in it |
|---|---|
| `outputs/notes/<setup>/<safeguard>/videoNN.json` | every note, with its frames, timeline, input hash and the calls it took (tokens, seconds, peak memory) |
| `outputs/claims/` | the claims extracted from each note, in the same layout |
| `outputs/scores/scores.csv` | one row per note, with the clipping claim and whether it is right, the steps and instruments found, invented details, calls, tokens and seconds |
| `outputs/scores/summary.csv`, `e0.csv` | the same by setup and safeguard, and the perception check |
| `outputs/stats/` | the paired statistics (exact McNemar with Holm's correction, bootstrap intervals, Wilcoxon) on the 15 test videos, on all 30, and for X1 |
| `outputs/figures/` | the report's figures, and `tab_vs_s0.tex`, the table of notes each safeguard fixes and breaks (the figure with video frames is not in git) |
| `outputs/observations/` | S1's frame descriptions, saved per frame |
| `outputs/checkers/` | the HHEM and judge verdicts for every sentence |
| `outputs/perception/` | E0, the clips-visible answers and the blind note |
| `outputs/detector/` | timelines and checks for every detector I tried, `lovit_tools` is the one used |

## Reproducing

- One seed (42) everywhere, for the split, the frame sampling and the bootstrap, and greedy decoding with at most
  1,200 new tokens.
- A note is only written if no saved note has the same input hash (prompt version, model, frames with their file
  paths, timeline), so a cut-short run picks up where it stopped. Since the frame paths are part of the hash, a new
  machine writes every note again instead of reusing the saved ones.
- On the M5 an S0 note takes about 30–40 seconds and an S6 note about two and a half minutes. Everything above took
  about 40 hours of model time: about 27 hours writing the notes, 11 pulling the claims out of them and 1.5 for the
  checkers, plus a few more for the frames, the detectors (about an hour for each ResNet-50) and the probes.
- Without the dataset or the models, `stats.py` and `x3_writers.py` rebuild every table under `stats/` from the saved
  scores in a few seconds, the same as in the repo (`--target packaging` or `--target cleaning` for X7,
  `SURGNOTES_CONFIG=config_internvl3.toml` for X3). `score_all.py` and `report_figures.py` also read the fact sheets
  and frames, so they need step 1 first.
- `config.toml` sets `battery_ok = true`, so long runs keep going on battery. Each run script checks the power and
  the free disk space before it starts.

## Credits

Cholec80 (Twinanda et al., 2017, CAMMA), Qwen2.5-VL, Llama 3.1, HHEM-2.1-Open (Vectara) and InternVL3. The temporal
step model follows the design of LoViT (Liu et al., 2025).
