"""All model calls go through ask(), so moving to CUDA only means replacing this file"""
import time

import mlx.core as mx
from mlx_vlm import generate, load
from mlx_vlm.prompt_utils import apply_chat_template

# InternVL3 chat format ("internvl2_5" template from the model's conversation.py)
INTERNVL_SYSTEM = "你是书生·万象，英文名是InternVL，是由上海人工智能实验室、清华大学及多家合作单位联合开发的多模态大语言模型。"


def internvl_prompt(messages):
    """InternVL prompt with every image kept in place (mlx-vlm puts all images first,
    which separates the frames from their times)"""
    out = f"<|im_start|>system\n{INTERNVL_SYSTEM}<|im_end|>\n"
    for m in messages:
        c = m["content"]
        text = c if isinstance(c, str) else "".join("<image>" if x["type"] == "image" else x["text"] for x in c)
        out += f"<|im_start|>{m['role']}\n{text}<|im_end|>\n"
    return out + "<|im_start|>assistant\n"


class Model:
    def __init__(self, model_id, thinking=None, max_tiles=None):
        self.model_id = model_id
        self.thinking = thinking
        self.model, self.processor = load(model_id)
        self.internvl = getattr(self.model.config, "model_type", None) == "internvl_chat"
        if max_tiles is not None:
            # one tile per frame like InternVL does for video (default is up to 12 tiles)
            self.processor.image_processor.dynamic_max_num = max_tiles

    def ask(self, messages, images=(), max_tokens=1200):
        """One chat call. Image slots ({"type": "image"}) are filled from images in order"""
        images = [str(p) for p in images]
        if self.internvl:
            prompt = internvl_prompt(messages)
        else:
            prompt = apply_chat_template(self.processor, self.model.config, messages, num_images=len(images),
                                         enable_thinking=self.thinking)
        t0 = time.perf_counter()
        res = generate(self.model, self.processor, prompt, image=images or None,
                       max_tokens=max_tokens, temperature=0.0, verbose=False)
        seconds = time.perf_counter() - t0
        mx.clear_cache()
        return {
            "text": res.text.strip(),
            "prompt_tokens": res.prompt_tokens,
            "generation_tokens": res.generation_tokens,
            "seconds": round(seconds, 2),
            "peak_memory_gb": round(res.peak_memory, 2),
            "hit_cap": res.generation_tokens >= max_tokens,
        }
