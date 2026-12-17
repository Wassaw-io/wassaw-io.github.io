"""A small open language model on a laptop CPU, with greedy decoding so every run gives the same output.

    from local_llm import LLM
    llm = LLM()
    llm.choose(["Is 3 larger than 2?"], ["Yes", "No"])   # one forward pass per prompt
    llm.generate(["Write a haiku."], max_new_tokens=40)

No API is called.  The weights are Qwen/Qwen2.5-1.5B-Instruct from Hugging Face.
"""
from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


class LLM:
    def __init__(self, name: str = MODEL):
        self.tok = AutoTokenizer.from_pretrained(name)
        self.tok.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
        self.model.eval()

    def _batch(self, prompts, system):
        msgs = [([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": p}] for p in prompts]
        text = [self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
        return self.tok(text, return_tensors="pt", padding=True)

    @torch.inference_mode()
    def choose(self, prompts, options, system=None, batch=16):
        """For each prompt, the option whose first token the model rates most likely.
        The options must start with different tokens."""
        ids = [self.tok.encode(o, add_special_tokens=False)[0] for o in options]
        assert len(set(ids)) == len(ids), "options share a first token"
        out = []
        for i in range(0, len(prompts), batch):
            enc = self._batch(prompts[i:i + batch], system)
            logits = self.model(**enc, logits_to_keep=1).logits[:, -1, ids].float()
            p = torch.softmax(logits, -1)
            for row in p:
                k = int(row.argmax())
                out.append((options[k], float(row[k])))
        return out

    @torch.inference_mode()
    def generate(self, prompts, max_new_tokens=80, system=None, batch=8):
        out = []
        for i in range(0, len(prompts), batch):
            enc = self._batch(prompts[i:i + batch], system)
            g = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                    temperature=None, top_p=None, top_k=None,
                                    pad_token_id=self.tok.eos_token_id)
            out += self.tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return out
