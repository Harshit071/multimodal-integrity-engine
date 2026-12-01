"""Risk banding and plain-language explanations."""

from __future__ import annotations

from .config import Config


def risk_level(ok: bool, peer_pct: float, external_pct: float, ai_pct: float,
               cfg: Config) -> str:
    """Similarity drives HIGH. AI likelihood alone can only raise a file to
    MEDIUM, because perplexity heuristics are not reliable enough to justify a
    penalty without a human reading the text."""
    if not ok:
        return "NOT_EVALUATED"
    similarity = max(peer_pct, external_pct)
    if similarity >= cfg.risk_high_similarity_pct:
        return "HIGH"
    if similarity >= cfg.risk_medium_similarity_pct or ai_pct >= cfg.risk_ai_flag_pct:
        return "MEDIUM"
    return "LOW"


def _where(sources: dict[str, dict]) -> str:
    parts = []
    for name, info in sorted(sources.items(), key=lambda kv: -kv[1]["pct"]):
        kinds = "/".join(sorted(info["types"]))
        parts.append(f"{name} ({info['pct']:.1f}% of text, {info['n']} passage"
                     f"{'s' if info['n'] != 1 else ''}, {kinds})")
    return "; ".join(parts)


def explain(peer_sources: dict[str, dict], ext_sources: dict[str, dict],
            peer_pct: float, ext_pct: float, ai: dict, boilerplate_words: int,
            risk: str, cfg: Config) -> str:
    lines = []
    if peer_sources:
        lines.append(f"Internal overlap {peer_pct:.1f}%: {_where(peer_sources)}.")
    else:
        lines.append("No overlap with other submissions above threshold.")
    if ext_sources:
        lines.append(f"External overlap {ext_pct:.1f}%: {_where(ext_sources)}.")
    else:
        lines.append("No overlap with the reference corpus.")
    ai_line = f"AI-likelihood {ai['probability']:.1f}% ({ai['confidence']} confidence)"
    found = ai.get("signals", {}).get("stock_phrases_found") or []
    if found:
        ai_line += f"; stock phrases: {', '.join(found[:6])}"
    if ai.get("note"):
        ai_line += f"; {ai['note']}"
    lines.append(ai_line + ".")
    if boilerplate_words:
        lines.append(f"{boilerplate_words} words of shared template text (case prompt, "
                     "instructions, citations) were excluded before scoring.")
    if (risk == "MEDIUM" and max(peer_pct, ext_pct) < cfg.risk_medium_similarity_pct
            and ai["probability"] >= cfg.risk_ai_flag_pct):
        lines.append("Flagged for review on AI-likelihood alone; this is not evidence "
                     "of copying.")
    return " ".join(lines)
