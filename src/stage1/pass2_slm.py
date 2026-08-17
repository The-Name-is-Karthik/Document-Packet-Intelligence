from __future__ import annotations

import json
import re
from typing import Any, Callable

GenerateFn = Callable[[str], str]

_JSON = re.compile(r"\{[^{}]*\}", re.DOTALL)

# Near SHORT threshold 0.62 — not the wide 0.15–0.85 HGB “borderline” band.
PASS2_LOW = 0.40
PASS2_HIGH = 0.70
VOTE_FLOOR = 0.35
VOTE_SPLIT_P = 0.72
MIN_ALNUM = 40


def seam_windows(prev_text: str, curr_text: str, n_tokens: int = 200) -> tuple[str, str]:
    """Last n whitespace tokens of A + first n of B (approx. 200+200 token seam)."""
    a = (prev_text or "").split()
    b = (curr_text or "").split()
    return " ".join(a[-n_tokens:]), " ".join(b[:n_tokens])


def alnum_count(text: str) -> int:
    return sum(ch.isalnum() for ch in (text or ""))


def is_weak_ocr(text: str, min_alnum: int = MIN_ALNUM) -> bool:
    """Skip SLM on almost-empty / garbage OCR pages; HGB+vision owns those."""
    return alnum_count(text) < min_alnum


def in_pass2_band(p: float, low: float = PASS2_LOW, high: float = PASS2_HIGH) -> bool:
    return low < float(p) < high


def apply_split_vote(
    p_hgb: float,
    split: bool,
    *,
    floor: float = VOTE_FLOOR,
    split_p: float = VOTE_SPLIT_P,
) -> float:
    """Yes/no vote. Never blend an uncalibrated SLM probability into HGB."""
    if split and float(p_hgb) > floor:
        return float(max(p_hgb, split_p))
    return float(p_hgb)


def build_seam_prompt(tail: str, head: str) -> str:
    return (
        "Decide if page B starts a NEW independent document after page A. "
        "Return JSON only: {\"split\": true} or {\"split\": false}. No other keys.\n"
        "Examples:\n"
        "A: INVOICE #8821 Amount due EUR 1200 VAT 21%\n"
        "B: Curriculum Vitae Jane Doe Education MSc\n"
        "{\"split\": true}\n"
        "A: Verslag veiligheidsschouw Gembo terrein. Locatie 1 trailerhelling.\n"
        "B: Verslag veiligheidsschouw Gembo terrein. Locatie 2 het water.\n"
        "{\"split\": false}\n"
        "A: Met vriendelijke groet, Klachtencoördinator Stadsdeel Noord\n"
        "B: INTENTIEOVEREENKOMST DE ONDERGETEKENDEN Gemeente Amsterdam\n"
        "{\"split\": true}\n"
        "--- PAGE A TAIL ---\n"
        f"{tail}\n"
        "--- PAGE B HEAD ---\n"
        f"{head}\n"
    )


def build_type_prompt(text: str, labels: list[str]) -> str:
    allowed = ", ".join(labels)
    clip = " ".join((text or "").split()[:220])
    return (
        "Classify this document first page. "
        f"Return JSON only: {{\"type\": \"<one of: {allowed}>\"}}.\n"
        "--- PAGE ---\n"
        f"{clip}\n"
    )


def parse_split_json(raw: str) -> tuple[bool, float] | None:
    if not raw:
        return None
    m = _JSON.search(raw)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if "split" not in obj:
        return None
    split = obj["split"]
    if isinstance(split, str):
        split = split.lower() in ("true", "1", "yes")
    split = bool(split)
    dummy_p = 0.9 if split else 0.1
    return split, dummy_p


def parse_type_json(raw: str, labels: list[str]) -> str | None:
    if not raw:
        return None
    m = _JSON.search(raw)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    val = obj.get("type") or obj.get("label") or obj.get("document_type")
    if not isinstance(val, str):
        return None
    key = val.strip().lower()
    by_lower = {lab.lower(): lab for lab in labels}
    if key in by_lower:
        return by_lower[key]
    for lab in labels:
        if lab.lower() in key or key in lab.lower():
            return lab
    return None


class Pass2SeamClassifier:
    """Qwen2.5-0.5B-Instruct: yes/no seam vote + optional root-page type. Lazy-loaded."""

    def __init__(
        self,
        generate_fn: GenerateFn | None = None,
        model_id: str = "Qwen/Qwen2.5-0.5B-Instruct",
        n_tokens: int = 200,
        blend: float = 0.6,
        low: float = PASS2_LOW,
        high: float = PASS2_HIGH,
        vote_floor: float = VOTE_FLOOR,
        split_p: float = VOTE_SPLIT_P,
        min_alnum: int = MIN_ALNUM,
    ):
        self.generate_fn = generate_fn
        self.model_id = model_id
        self.n_tokens = n_tokens
        self.blend = blend  # unused; kept so old callers do not break
        self.low = low
        self.high = high
        self.vote_floor = vote_floor
        self.split_p = split_p
        self.min_alnum = min_alnum
        self._model = None
        self._tokenizer = None

    def should_query(self, prev: dict[str, Any], curr: dict[str, Any], p_hgb: float) -> bool:
        if not in_pass2_band(p_hgb, self.low, self.high):
            return False
        if is_weak_ocr(prev.get("text") or "", self.min_alnum):
            return False
        if is_weak_ocr(curr.get("text") or "", self.min_alnum):
            return False
        return True

    def _ensure_model(self) -> None:
        if self.generate_fn is not None or self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        dtype = torch.float16 if torch.backends.mps.is_available() else torch.float32
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        ).to(device)
        self._model.eval()
        self._device = device

        def _gen(prompt: str) -> str:
            messages = [{"role": "user", "content": prompt}]
            text = self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self._tokenizer(text, return_tensors="pt").to(self._device)
            with torch.no_grad():
                out = self._model.generate(
                    **inputs,
                    max_new_tokens=48,
                    do_sample=False,
                    pad_token_id=self._tokenizer.eos_token_id,
                )
            gen = out[0, inputs["input_ids"].shape[1] :]
            return self._tokenizer.decode(gen, skip_special_tokens=True)

        self.generate_fn = _gen

    def refine_pair(self, prev: dict[str, Any], curr: dict[str, Any], p_hgb: float) -> float:
        if not self.should_query(prev, curr, p_hgb):
            return float(p_hgb)
        self._ensure_model()
        if self.generate_fn is None:
            return float(p_hgb)
        tail, head = seam_windows(prev.get("text") or "", curr.get("text") or "", self.n_tokens)
        raw = self.generate_fn(build_seam_prompt(tail, head))
        parsed = parse_split_json(raw)
        if parsed is None:
            return float(p_hgb)
        split, _ = parsed
        return apply_split_vote(p_hgb, split, floor=self.vote_floor, split_p=self.split_p)

    def predict_type(self, page: dict[str, Any], labels: list[str]) -> str | None:
        text = page.get("text") or ""
        if is_weak_ocr(text, self.min_alnum):
            return None
        self._ensure_model()
        if self.generate_fn is None:
            return None
        raw = self.generate_fn(build_type_prompt(text, labels))
        return parse_type_json(raw, labels)

    def unload(self) -> None:
        if self._model is None:
            return
        self._model = None
        self._tokenizer = None
        self.generate_fn = None
        try:
            import gc

            import torch

            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
        except Exception:
            pass
