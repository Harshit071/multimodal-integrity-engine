"""AI-generated text likelihood from perplexity and burstiness heuristics.

Four interpretable signals, each mapped to [0, 1] where 1 means "AI-like":

* Perplexity under a small causal LM (distilgpt2). LLM output is
  predictable, so its perplexity is low.
* Burstiness: spread of per-sentence log-perplexity. Human writing mixes
  plain and surprising sentences; LLM text is uniformly smooth.
* Sentence length variation (coefficient of variation of words per sentence).
* Density of stock LLM phrasing ("it is important to note", "holistic", ...).

The weighted average of the signals is the reported probability (burstiness
currently carries weight 0, see PARAMS). The
weights and midpoints are fixed constants (no training), so the result is
reproducible and every report shows the per-signal breakdown. It is a
screening signal, never proof: see EVALUATION.md for failure modes.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .models import Document, Modality

log = logging.getLogger(__name__)

STOCK_PHRASES = [
    "it is important to note", "it is worth noting", "in today's", "rapidly evolving",
    "landscape", "first and foremost", "furthermore", "moreover", "additionally",
    "in conclusion", "ultimately", "holistic", "multifaceted", "seamless", "leverage",
    "leveraging", "pivotal", "crucial role", "robust", "foster", "navigate",
    "unlock the full potential", "delve", "plays a crucial", "key factors",
    "by embracing", "comprehensive", "ever-changing", "transformative", "endeavor",
]

# Signal parameters: (midpoint, scale, weight). sigmoid((mid - x) / scale) for
# perplexity, burstiness and length CV (lower is more AI-like);
# sigmoid((x - mid) / scale) for phrase density (higher is more AI-like).
# Burstiness has weight 0: on our data it did not separate AI from human text
# (both 0.76 to 1.05 nats), so it is reported as a diagnostic only.
PARAMS = {
    "log_perplexity": (3.55, 0.20, 0.45),
    "burstiness": (0.42, 0.08, 0.0),
    "length_cv": (0.38, 0.08, 0.20),
    "stock_phrase_per_100w": (0.80, 0.35, 0.35),
}


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


@dataclass
class AIResult:
    probability: float
    confidence: str
    signals: dict
    note: str = ""


class PerplexityScorer:
    def __init__(self, model_name: str = "distilgpt2", device: str = "cpu"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        log.info("Loading perplexity model '%s'", model_name)
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(device).eval()
        self.device = device
        self.window = min(512, getattr(self.model.config, "n_positions", 512))

    def token_nll(self, text: str) -> tuple[np.ndarray, list[tuple[int, int]]]:
        """Per-token negative log-likelihood and character offsets of each token."""
        enc = self.tok(text, return_offsets_mapping=True)
        ids, offsets = enc["input_ids"], enc["offset_mapping"]
        nll = np.full(len(ids), np.nan, dtype=np.float64)
        stride = self.window // 2
        with self.torch.no_grad():
            for begin in range(0, max(len(ids) - 1, 1), stride):
                end = min(begin + self.window, len(ids))
                chunk = self.torch.tensor([ids[begin:end]], device=self.device)
                logits = self.model(chunk).logits[0, :-1]
                logp = self.torch.log_softmax(logits.float(), dim=-1)
                target = chunk[0, 1:]
                vals = -logp.gather(1, target.unsqueeze(1)).squeeze(1).cpu().numpy()
                for k, v in enumerate(vals):
                    pos = begin + 1 + k
                    if math.isnan(nll[pos]):  # keep the value scored with most context
                        nll[pos] = v
                if end == len(ids):
                    break
        return nll, offsets


@lru_cache(maxsize=1)
def get_scorer(model_name: str, device: str) -> PerplexityScorer:
    return PerplexityScorer(model_name, device)


def compute_signals(doc: Document, scorer: PerplexityScorer) -> dict:
    sentences = [s.text for s in doc.sentences if s.n_words >= 3]
    text = " ".join(sentences)
    nll, offsets = scorer.token_nll(text)

    # Map tokens to sentences by character offset to get per-sentence perplexity.
    bounds, pos = [], 0
    for s in sentences:
        bounds.append((pos, pos + len(s)))
        pos += len(s) + 1
    sent_logppl = []
    for a, b in bounds:
        vals = [v for v, (o0, _) in zip(nll, offsets) if a <= o0 < b and not math.isnan(v)]
        if len(vals) >= 5:
            sent_logppl.append(float(np.mean(vals)))

    lengths = np.array([len(s.split()) for s in sentences], dtype=float)
    lower = text.lower()
    n_words = max(len(text.split()), 1)
    hits = {p: lower.count(p) for p in STOCK_PHRASES if p in lower}
    return {
        "log_perplexity": float(np.nanmean(nll)),
        "perplexity": float(math.exp(np.nanmean(nll))),
        "burstiness": float(np.std(sent_logppl)) if len(sent_logppl) >= 5 else float("nan"),
        "length_cv": float(lengths.std() / lengths.mean()) if len(lengths) > 1 else float("nan"),
        "stock_phrase_per_100w": 100.0 * sum(hits.values()) / n_words,
        "stock_phrases_found": sorted(hits),
        "n_words": n_words,
    }


def combine(signals: dict) -> tuple[float, dict]:
    parts, total_w, acc = {}, 0.0, 0.0
    for name, (mid, scale, weight) in PARAMS.items():
        x = signals.get(name)
        if x is None or (isinstance(x, float) and math.isnan(x)):
            continue
        z = (x - mid) / scale if name == "stock_phrase_per_100w" else (mid - x) / scale
        s = _sigmoid(z)
        parts[name] = round(s, 3)
        acc += weight * s
        total_w += weight
    prob = acc / total_w if total_w else 0.0
    return round(100.0 * prob, 1), parts


def estimate_ai_likelihood(doc: Document, scorer: PerplexityScorer | None,
                           min_words: int) -> AIResult:
    if scorer is None:
        return AIResult(0.0, "none", {}, "AI detector disabled")
    signals = compute_signals(doc, scorer)
    prob, parts = combine(signals)
    notes = []
    confidence = "medium"
    if signals["n_words"] < min_words:
        confidence = "low"
        notes.append(f"short text ({signals['n_words']} words)")
    if doc.modality is Modality.AUDIO:
        confidence = "low"
        notes.append("speech transcript: punctuation and phrasing come from ASR")
    rounded = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in signals.items()}
    rounded["signal_scores"] = parts
    return AIResult(prob, confidence, rounded, "; ".join(notes))
