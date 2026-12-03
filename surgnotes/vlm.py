"""All model calls go through ask(), so moving to CUDA only means replacing this file"""
import time

import mlx.core as mx
from mlx_vlm import generate, load
from mlx_vlm.prompt_utils import apply_chat_template


class Model:
    def __init__(self, model_id, thinking=None):
        self.model_id = model_id
        self.thinking = thinking
        self.model, self.processor = load(model_id)

    def ask(self, messages, images=(), max_tokens=1200):
        """One chat call. Image slots ({"type": "image"}) are filled from images in order"""
        images = [str(p) for p in images]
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
