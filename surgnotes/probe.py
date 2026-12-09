"""X2: the writer's hidden states for a real prompt (one forward pass, no generation).

For every layer we keep the mean over each frame's image tokens and the last prompt token.
Image tokens come before the timeline, so with causal attention the frame means can't see it"""
import mlx.core as mx
import numpy as np
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import prepare_inputs, should_add_special_tokens


class Recorder:
    """Wraps a decoder layer and saves its outputs"""

    def __init__(self, layer, frame_weights, keep_input, out):
        self.layer = layer
        self.frame_weights = frame_weights
        self.keep_input = keep_input
        self.out = out

    def __getattr__(self, name):          # the model reads layers[0].self_attn.rotary_emb
        return getattr(self.layer, name)

    def read(self, h):
        h32 = h[0].astype(mx.float32)
        frames = self.frame_weights @ h32           # (n_frames, dim): mean over each frame's image tokens
        last = h32[-1]
        mx.eval(frames, last)
        self.out.append((np.array(frames, dtype=np.float16), np.array(last, dtype=np.float16)))

    def __call__(self, x, *args, **kwargs):
        if self.keep_input:
            self.read(x)
        h = self.layer(x, *args, **kwargs)
        self.read(h)
        mx.eval(h)
        return h


def image_spans(input_ids, image_token_id):
    """(start, end) of each run of image tokens, in prompt order"""
    is_img = np.array(input_ids[0]) == image_token_id
    edges = np.flatnonzero(np.diff(np.concatenate([[0], is_img.astype(int), [0]])))
    return list(zip(edges[::2], edges[1::2]))


def hidden_readouts(model, processor, messages, images):
    """One forward pass over the writer's prompt, returns per-layer frame means and last-token states"""
    images = [str(p) for p in images]
    prompt = apply_chat_template(processor, model.config, messages, num_images=len(images), enable_thinking=None)
    inputs = prepare_inputs(processor, images=images, prompts=prompt,
                            image_token_index=getattr(model.config, "image_token_index", None),
                            add_special_tokens=should_add_special_tokens(model.config.model_type, processor))
    input_ids = inputs["input_ids"]
    spans = image_spans(input_ids, model.config.image_token_id)
    if len(spans) != len(images):
        raise ValueError(f"{len(spans)} image-token runs for {len(images)} images")
    n_tokens = input_ids.shape[1]
    w = np.zeros((len(spans), n_tokens), dtype=np.float32)
    for k, (a, b) in enumerate(spans):
        w[k, a:b] = 1.0 / (b - a)
    w = mx.array(w)

    extra = {k: v for k, v in inputs.items() if k not in ("input_ids", "pixel_values", "attention_mask")}
    emb = model.get_input_embeddings(input_ids, inputs["pixel_values"], mask=inputs.get("attention_mask"), **extra)

    lm = model.language_model.model
    original = list(lm.layers)
    out = []
    try:
        for i, layer in enumerate(original):
            lm.layers[i] = Recorder(layer, w, i == 0, out)
        h = lm(input_ids, inputs_embeds=emb.inputs_embeds, position_ids=emb.position_ids)   # skips the output layer
        mx.eval(h)
    finally:
        for i, layer in enumerate(original):
            lm.layers[i] = layer
        mx.clear_cache()
    return {
        "frames": np.stack([f for f, _ in out]),
        "last": np.stack([l for _, l in out]),
        "n_tokens": n_tokens,
        "tokens_per_frame": [int(b - a) for a, b in spans],
    }
