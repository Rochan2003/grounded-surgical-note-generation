# Grounded Surgical Note Generation

Applied research on generating operative notes from laparoscopic surgery video with a vision-language model (Qwen2.5-VL-7B, 4-bit MLX), using the Cholec80 dataset.

**Question:** when the video, the model's textbook memory and a step-detector tool disagree, which one does the note follow, and which safeguards fix which kind of error, at what cost?

Status: work in progress (CS6180 Generative AI final project, Fall 2026).

## Layout
- `surgnotes/`: label reading and fact sheets, frame sampling, the setup builder, the model wrapper and the prompts
- `scripts/`: run scripts
- `config.toml`: seed, paths and model settings

## Data
Cholec80 (CAMMA, CC BY-NC-SA 4.0) is downloaded separately from the CAMMA website. No frames or videos are stored in this repo.
