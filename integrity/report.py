"""JSON and Markdown report writers, plus the batch summary matrix."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from . import matching
from .config import Config
from .models import Document, Modality, Sentence
from .pipeline import DocResult


def fmt_ts(seconds: float) -> str:
    s = int(round(seconds))
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def location(doc: Document, sents: list[Sentence], prefix: str) -> dict:
    loc: dict = {}
    if doc.modality is Modality.AUDIO:
        start = min(s.start for s in sents if s.start is not None)
        end = max(s.end for s in sents if s.end is not None)
        loc[f"{prefix}_timestamp"] = f"{fmt_ts(start)} - {fmt_ts(end)}"
        return loc
    pages = sorted({s.page for s in sents if s.page is not None})
    if pages:
        loc[f"{prefix}_page"] = pages[0] if len(pages) == 1 else f"{pages[0]}-{pages[-1]}"
        if doc.page_estimated:
            loc[f"{prefix}_page_estimated"] = True
    paras = sorted({s.paragraph for s in sents if s.paragraph is not None})
    if paras:
        loc[f"{prefix}_paragraph"] = (paras[0] if len(paras) == 1
                                      else f"{paras[0]}-{paras[-1]}")
    return loc


def _loc_text(loc: dict, prefix: str) -> str:
    if f"{prefix}_timestamp" in loc:
        return loc[f"{prefix}_timestamp"]
    parts = []
    if f"{prefix}_page" in loc:
        est = "~" if loc.get(f"{prefix}_page_estimated") else ""
        parts.append(f"p.{est}{loc[f'{prefix}_page']}")
    if f"{prefix}_paragraph" in loc:
        parts.append(f"para {loc[f'{prefix}_paragraph']}")
    return ", ".join(parts) or "n/a"


def passage_json(p: matching.Passage, query: Document, source: Document,
                 cfg: Config) -> dict:
    q_text = " ".join(s.text for s in p.query_sentences)
    s_text = " ".join(s.text for s in p.source_sentences)
    lex = matching.lexical_metrics(q_text, s_text)
    loc = location(query, p.query_sentences, "query")
    loc.update(location(source, p.source_sentences, "matched"))
    return {
        "matched_file": source.doc_id,
        "matched_modality": source.modality.value if source.modality else None,
        "similarity_score": round(p.score, 3),
        "chunk_similarity": round(p.chunk_score, 3),
        "match_type": matching.match_type(lex["jaccard"], cfg),
        "lexical_overlap": lex,
        "query_passage": q_text,
        "matched_passage": s_text,
        "location": loc,
        "sentence_alignments": [
            {"query_sentence": query.sentences[e.query_sid].text,
             "matched_sentence": source.sentences[e.source_sid].text,
             "cosine": round(e.score, 3),
             **matching.lexical_metrics(query.sentences[e.query_sid].text,
                                        source.sentences[e.source_sid].text)}
            for e in p.evidence
        ],
    }


def result_json(res: DocResult, subs: dict[str, Document], refs: dict[str, Document],
                cfg: Config) -> dict:
    doc = res.doc
    peer, multimodal = [], []
    for p in res.peer_passages:
        src = subs[p.source_doc]
        item = passage_json(p, doc, src, cfg)
        same_family = doc.modality and src.modality and doc.modality.family == src.modality.family
        (peer if same_family else multimodal).append(item)
    external = [passage_json(p, doc, refs[p.source_doc], cfg) for p in res.external_passages]
    ai = res.ai
    return {
        "document_id": doc.doc_id,
        "modality": doc.modality.value if doc.modality else None,
        "status": doc.status.value,
        "status_message": doc.message,
        "total_integrity_risk": res.risk,
        "scores": {
            "peer_similarity_percentage": res.peer_pct,
            "external_similarity_percentage": res.external_pct,
            "ai_generated_probability": ai.probability if ai else None,
        },
        "peer_matches": peer,
        "multimodal_matches": multimodal,
        "external_matches": external,
        "per_source_overlap_percentage": {
            "internal": dict(sorted(res.pair_overlap.items(), key=lambda kv: -kv[1])),
            "external": dict(sorted(res.external_overlap.items(), key=lambda kv: -kv[1])),
        },
        "ai_analysis": ({"probability": ai.probability, "confidence": ai.confidence,
                         "signals": ai.signals, "note": ai.note} if ai else None),
        "boilerplate": {"sentences_excluded": res.boilerplate_sentences,
                        "words_excluded": res.boilerplate_words,
                        "examples": [s.text for s in doc.sentences if s.boilerplate][:3]},
        "explanations": res.explanation,
        "metadata": {**doc.meta, "sentences": len(doc.sentences),
                     "chunks": len(doc.chunks)},
    }


# ---------------------------------------------------------------- markdown
def _md_escape(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _md_matches(title: str, items: list[dict], query_label: str, limit: int) -> list[str]:
    if not items:
        return []
    out = [f"## {title}", "",
           "| # | Source | Query location | Source location | Cosine | Word Jaccard | Type |",
           "|---|---|---|---|---|---|---|"]
    for i, m in enumerate(items[:limit], 1):
        out.append(f"| {i} | `{m['matched_file']}` | {_loc_text(m['location'], 'query')} | "
                   f"{_loc_text(m['location'], 'matched')} | {m['similarity_score']:.2f} | "
                   f"{m['lexical_overlap']['jaccard']:.2f} | {m['match_type']} |")
    out.append("")
    for i, m in enumerate(items[:limit], 1):
        out += [f"### {i}. `{m['matched_file']}` ({m['match_type']}, cosine "
                f"{m['similarity_score']:.2f})", "",
                f"**This {query_label}** ({_loc_text(m['location'], 'query')}):", "",
                f"> {m['query_passage']}", "",
                f"**Source** `{m['matched_file']}` ({_loc_text(m['location'], 'matched')}):",
                "", f"> {m['matched_passage']}", ""]
        if m["match_type"] != "verbatim" and len(m["sentence_alignments"]) > 1:
            out += ["Sentence alignment:", "",
                    "| This submission | Source | Cosine | Jaccard |", "|---|---|---|---|"]
            out += [f"| {_md_escape(a['query_sentence'])} | {_md_escape(a['matched_sentence'])}"
                    f" | {a['cosine']:.2f} | {a['jaccard']:.2f} |"
                    for a in m["sentence_alignments"]]
            out.append("")
    if len(items) > limit:
        out += [f"_{len(items) - limit} more passages in the JSON report._", ""]
    return out


def result_markdown(data: dict, cfg: Config) -> str:
    s = data["scores"]
    lines = [f"# Integrity report: `{data['document_id']}`", "",
             f"**Overall risk: {data['total_integrity_risk']}**", ""]
    if data["status"] != "ok":
        lines += [f"Status: `{data['status']}`. {data['status_message']}.", "",
                  "This file was not scored. Ask the submitter for a readable copy.", ""]
        return "\n".join(lines)
    ai = data["ai_analysis"] or {}
    lines += ["| Signal | Value |", "|---|---|",
              f"| Internal peer similarity | {s['peer_similarity_percentage']:.1f}% |",
              f"| External (reference) similarity | {s['external_similarity_percentage']:.1f}% |",
              f"| AI-generated likelihood | {s['ai_generated_probability']:.1f}% "
              f"({ai.get('confidence', 'n/a')} confidence) |",
              f"| Template text excluded | {data['boilerplate']['words_excluded']} words |",
              "", "## Summary", "", data["explanations"], ""]
    label = "submission"
    limit = cfg.max_matches_in_markdown
    lines += _md_matches("Cross-modal matches (speech vs. written)",
                         data["multimodal_matches"], label, limit)
    lines += _md_matches("Peer matches", data["peer_matches"], label, limit)
    lines += _md_matches("External reference matches", data["external_matches"], label, limit)
    if not (data["peer_matches"] or data["multimodal_matches"] or data["external_matches"]):
        lines += ["## Matches", "", "None above threshold.", ""]
    sig = ai.get("signals", {})
    if sig:
        lines += ["## AI-likelihood breakdown", "",
                  "| Signal | Raw value | AI-like score (0 to 1) |", "|---|---|---|"]
        scores = sig.get("signal_scores", {})
        for key, label_ in [("log_perplexity", "Log-perplexity (distilgpt2)"),
                            ("burstiness", "Burstiness (diagnostic only, weight 0)"),
                            ("length_cv", "Sentence length variation"),
                            ("stock_phrase_per_100w", "Stock LLM phrases per 100 words")]:
            raw = sig.get(key)
            raw_s = f"{raw:.3f}" if isinstance(raw, (int, float)) else "n/a"
            lines.append(f"| {label_} | {raw_s} | {scores.get(key, 'n/a')} |")
        if ai.get("note"):
            lines += ["", f"Note: {ai['note']}."]
        lines.append("")
    if data["boilerplate"]["examples"]:
        lines += ["## Excluded template text (sample)", ""]
        lines += [f"- {_md_escape(t)}" for t in data["boilerplate"]["examples"]]
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------- summary
def write_reports(results: list[DocResult], subs: dict[str, Document],
                  refs: dict[str, Document], cfg: Config, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    per_doc = out_dir / "documents"
    per_doc.mkdir(exist_ok=True)
    payloads = []
    for res in sorted(results, key=lambda r: r.doc.doc_id):
        data = result_json(res, subs, refs, cfg)
        stem = res.doc.doc_id.replace("/", "__")
        (per_doc / f"{stem}.json").write_text(json.dumps(data, indent=2, ensure_ascii=False)
                                              + "\n", encoding="utf-8")
        (per_doc / f"{stem}.md").write_text(result_markdown(data, cfg) + "\n", encoding="utf-8")
        payloads.append(data)

    ids = [p["document_id"] for p in payloads if p["status"] == "ok"]
    matrix = {r.doc.doc_id: r.pair_overlap for r in results if r.doc.ok}
    with (out_dir / "peer_overlap_matrix.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["query \\ source"] + ids)
        for q in ids:
            w.writerow([q] + [("" if q == s else matrix[q].get(s, 0.0)) for s in ids])

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "documents": len(payloads),
        "evaluated": len(ids),
        "not_evaluated": [{"document_id": p["document_id"], "status": p["status"],
                           "reason": p["status_message"]}
                          for p in payloads if p["status"] != "ok"],
        "results": [{"document_id": p["document_id"], "risk": p["total_integrity_risk"],
                     **p["scores"],
                     "top_internal_source": next(iter(p["per_source_overlap_percentage"]
                                                      ["internal"]), None),
                     "top_external_source": next(iter(p["per_source_overlap_percentage"]
                                                      ["external"]), None)}
                    for p in payloads],
        "peer_overlap_matrix": {q: {s: matrix[q].get(s, 0.0) for s in ids if s != q}
                                for q in ids},
        "config": cfg.to_dict(),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / "summary.md").write_text(summary_markdown(summary, ids) + "\n", encoding="utf-8")
    return summary


def _pct(v: float | None) -> str:
    return "-" if v is None else f"{v:.1f}"


def summary_markdown(summary: dict, ids: list[str]) -> str:
    order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2, "NOT_EVALUATED": 3}
    rows = sorted(summary["results"], key=lambda r: (order[r["risk"]], r["document_id"]))
    lines = ["# Batch integrity summary", "",
             f"{summary['evaluated']} of {summary['documents']} files evaluated "
             f"({summary['generated_at']}).", "",
             "| File | Risk | Peer % | External % | AI % | Top internal source | "
             "Top external source | Report |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        stem = r["document_id"].replace("/", "__")
        lines.append(f"| `{r['document_id']}` | {r['risk']} | "
                     f"{_pct(r['peer_similarity_percentage'])} | "
                     f"{_pct(r['external_similarity_percentage'])} | "
                     f"{_pct(r['ai_generated_probability'])} | {r['top_internal_source'] or '-'} | "
                     f"{r['top_external_source'] or '-'} | [md](documents/{stem}.md) |")
    if summary["not_evaluated"]:
        lines += ["", "## Files not evaluated", ""]
        lines += [f"- `{n['document_id']}` ({n['status']}): {n['reason']}"
                  for n in summary["not_evaluated"]]
    lines += ["", "## Peer overlap matrix", "",
              "Each cell is the % of the row document's scorable text matched in the "
              "column document. Blank cells are zero.", ""]
    short = [i.rsplit(".", 1)[0].replace("submission_", "s").replace("pitch_", "p") for i in ids]
    lines.append("| query \\ source | " + " | ".join(short) + " |")
    lines.append("|---" * (len(ids) + 1) + "|")
    m = summary["peer_overlap_matrix"]
    for q, qs in zip(ids, short):
        cells = []
        for s in ids:
            v = None if s == q else m[q].get(s, 0.0)
            cells.append("." if v is None else ("" if v == 0 else f"{v:.0f}"))
        lines.append(f"| **{qs}** | " + " | ".join(cells) + " |")
    lines += ["", "Short names: " + ", ".join(f"{s} = `{i}`" for s, i in zip(short, ids)) + "."]
    return "\n".join(lines)
