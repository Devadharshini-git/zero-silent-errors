"""The readers. PatramReader is the real one. FakeReader exists only to test the pipeline."""
import re

import pytesseract

from .fields import FIELDS


class PatramReader:
    def __init__(self, load_4bit=False):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        repo = "bharatgenai/Patram1.5-7B"   # gated: set HF_TOKEN
        self.torch = torch
        self.name = "patram:1.5" + (":4bit" if load_4bit else "")
        self.processor = AutoProcessor.from_pretrained(repo, trust_remote_code=True)
        extra = dict(trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="auto")
        if load_4bit:   # for small GPUs; calibrate with the same setting
            from transformers import BitsAndBytesConfig
            extra["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
        self.model = AutoModelForImageTextToText.from_pretrained(repo, **extra).eval()

    def ask(self, image, prompt):
        """Returns (text, lowest token probability, mean token probability)."""
        torch = self.torch
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image.convert("RGB")}, {"type": "text", "text": prompt}]}]
        inputs = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
        inputs = {k: (v.to(self.model.device, torch.bfloat16) if v.is_floating_point() else v.to(self.model.device))
                  for k, v in inputs.items()}
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=64, do_sample=False,
                                      return_dict_in_generate=True, output_scores=True)
        new = out.sequences[0, inputs["input_ids"].shape[1]:]
        probs = [torch.softmax(s[0].float(), -1)[t].item() for s, t in zip(out.scores, new)]
        text = self.processor.decode(new, skip_special_tokens=True).strip()
        return text, min(probs, default=0.0), sum(probs) / max(1, len(probs))


class FakeReader:
    """OCR + regex. NOT Patram. Numbers from it must never go in the write-up."""
    name = "fake-ocr (pipeline test only)"

    def ask(self, image, prompt):
        text = pytesseract.image_to_string(image)
        for name, pattern in FIELDS.values():
            if f" {name} " in prompt or f" {name}?" in prompt or f" {name}." in prompt:
                for line in text.splitlines():
                    if re.search(r"^\W*" + pattern + r"\b", line, re.I):
                        nums = re.findall(r"\d[\d.,]*", line)
                        if nums:
                            return nums[-1], 0.9, 0.95
        return "NONE", 0.5, 0.5


def make_reader(kind, load_4bit=False):
    return FakeReader() if kind == "fake" else PatramReader(load_4bit)
