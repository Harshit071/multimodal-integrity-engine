"""Score the pipeline against sample_submissions/dataset_manifest.json.

Produces evaluation/results.json and evaluation/results.md with:
  * pair-level confusion matrix for internal (peer + cross-modal) detection
  * pair-level confusion matrix for external (reference corpus) detection
  * document-level AI detection confusion matrix and risk-band accuracy
  * degraded-file handling checks and template (boilerplate) isolation checks
  * threshold sweep and ablations (boilerplate off, single-rule matching)

Usage:
    python scripts/evaluate.py [--input_dir sample_submissions] [--reference_dir reference_corpus]
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import logging
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from integrity import matching  # noqa: E402
from integrity.chunking import build_chunks  # noqa: E402
from integrity.config import Config  # noqa: E402
from integrity.pipeline import IntegrityPipeline, discover  # noqa: E402


def confusion(pred: set, truth: set, universe: set) -> dict:
    tp, fp = len(pred & truth), len(pred - truth)
    fn = len(truth - pred)
    tn = len(universe) - tp - fp - fn
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": round(precision, 3),
            "recall": round(recall, 3), "f1": round(f1, 3),
            "false_positives": sorted(map(sorted, pred - truth)),
            "false_negatives": sorted(map(sorted, truth - pred))}


class Harness:
    """Extract and embed once, then re-run matching under different settings."""

    def __init__(self, input_dir: Path, reference_dir: Path, cfg: Config):
        self.cfg = cfg
        self.pipe = IntegrityPipeline(cfg, enable_ai=False)
        self.docs = self.pipe.load(discover(input_dir), input_dir)
        self.subs = self.pipe.build_collection(self.docs, detect_boilerplate=True)
        self.refs = self.pipe.build_collection(
            self.pipe.load(discover(reference_dir), reference_dir), detect_boilerplate=False)
        self.boilerplate_flags = {d.doc_id: [s.boilerplate for s in d.sentences]
                                  for d in self.subs.ok_docs}

    def rechunk(self, cfg: Config, boilerplate: bool = True) -> None:
        for d in self.subs.ok_docs:
            for s, flag in zip(d.sentences, self.boilerplate_flags[d.doc_id]):
                s.boilerplate = flag and boilerplate
        for col in (self.subs, self.refs):
            for d in col.ok_docs:
                d.chunks = build_chunks(d, self.pipe.embedder.count_tokens,
                                        cfg.chunk_max_tokens, cfg.chunk_overlap_sentences)
                col.chunk_emb[d.doc_id] = self.pipe.embedder.encode([c.text for c in d.chunks])
            col.index = matching.build_chunk_index(col.ok_docs, col.chunk_emb, cfg)

    def pairs(self, cfg: Config) -> tuple[dict, dict]:
        internal, external = {}, {}
        for d in self.subs.ok_docs:
            q_c, q_s = self.subs.chunk_emb[d.doc_id], self.subs.sent_emb[d.doc_id]
            ev = matching.find_evidence(d, q_c, q_s, self.subs.index, self.subs.docs,
                                        self.subs.sent_emb, cfg, exclude_self=True)
            for src in {s for _, s in ev}:
                key = frozenset((d.doc_id, src))
                internal[key] = max(internal.get(key, 0.0),
                                    matching.coverage(d, ev, cfg, src))
            xe = matching.find_evidence(d, q_c, q_s, self.refs.index, self.refs.docs,
                                        self.refs.sent_emb, cfg, exclude_self=False)
            for src in {s for _, s in xe}:
                external[(d.doc_id, src)] = matching.coverage(d, xe, cfg, src)
        return internal, external


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", type=Path, default=ROOT / "sample_submissions")
    ap.add_argument("--reference_dir", type=Path, default=ROOT / "reference_corpus")
    ap.add_argument("--reports_dir", type=Path, default=ROOT / "reports",
                    help="Reports from run_integrity_check.py (used for risk/AI checks)")
    ap.add_argument("--out_dir", type=Path, default=ROOT / "evaluation")
    ap.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    warnings.filterwarnings("ignore")

    manifest = json.loads((args.input_dir / "dataset_manifest.json").read_text())
    cfg = Config.load(args.config)
    h = Harness(args.input_dir, args.reference_dir, cfg)
    ok_ids = sorted(d.doc_id for d in h.subs.ok_docs)
    pair_universe = {frozenset(p) for p in itertools.combinations(ok_ids, 2)}
    truth_int = {frozenset((p["a"], p["b"])) for p in manifest["peer_pairs"]}
    ref_ids = sorted(d.doc_id for d in h.refs.ok_docs)
    ext_universe = {frozenset((d, r)) for d in ok_ids for r in ref_ids}
    truth_ext = {frozenset((p["document"], p["reference"])) for p in manifest["external_pairs"]}

    def evaluate(cfg_: Config, boilerplate: bool = True) -> dict:
        h.rechunk(cfg_, boilerplate)
        internal, external = h.pairs(cfg_)
        res = {"internal": confusion(set(internal), truth_int, pair_universe),
               "external": confusion({frozenset(k) for k in external}, truth_ext,
                                     ext_universe),
               "internal_coverage": {" <-> ".join(sorted(k)): v for k, v in internal.items()},
               "external_coverage": {f"{a} -> {b}": v for (a, b), v in external.items()}}
        return res

    results: dict = {"config": cfg.to_dict()}
    results["main"] = evaluate(cfg)

    # Per-pair detail at the chosen operating point
    detail = []
    for p in manifest["peer_pairs"]:
        a, b = p["a"], p["b"]
        cov_ab = results["main"]["internal_coverage"].get(" <-> ".join(sorted((a, b))))
        detail.append({**p, "detected": cov_ab is not None, "max_coverage_pct": cov_ab})
    results["peer_pair_detail"] = detail

    # Lexical vs semantic evidence for the paraphrase pair (Scenario 2)
    d3, d7 = h.subs.docs["submission_03.docx"], h.subs.docs["submission_07.docx"]
    def body(d):
        return " ".join(s.text for s in d.sentences if not s.boilerplate)

    lex = matching.lexical_metrics(body(d3), body(d7))
    emb = h.pipe.embedder.encode([body(d3), body(d7)])
    results["paraphrase_pair"] = {"word_jaccard": lex["jaccard"],
                                  "char_ratio_levenshtein_like": lex["char_ratio"],
                                  "embedding_cosine": round(float(emb[0] @ emb[1]), 3)}

    # Sweep and ablations
    sweep = []
    for toks, cm, sm in itertools.product([64, 128, 256], [0.78, 0.80, 0.82, 0.85, 0.88],
                                          [0.85, 0.88]):
        c = copy.copy(cfg)
        c.chunk_max_tokens, c.chunk_match_threshold, c.sentence_match_threshold = toks, cm, sm
        r = evaluate(c)
        para = r["internal_coverage"].get("submission_03.docx <-> submission_07.docx", 0.0)
        sweep.append({"chunk_tokens": toks, "chunk_match": cm, "sentence_match": sm,
                      "internal_p": r["internal"]["precision"],
                      "internal_r": r["internal"]["recall"],
                      "external_p": r["external"]["precision"],
                      "external_r": r["external"]["recall"],
                      "paraphrase_coverage": para})
    results["sweep"] = sweep

    ablations = {}
    c = copy.copy(cfg)
    r = evaluate(c, boilerplate=False)
    ablations["no_boilerplate_filter"] = {k: r["internal"][k] for k in
                                          ("tp", "fp", "fn", "precision", "recall")}
    ablations["no_boilerplate_filter"]["false_positives"] = r["internal"]["false_positives"]
    c = copy.copy(cfg)
    c.chunk_match_threshold = 2.0  # disables passage rule (b): sentence rule only
    r = evaluate(c)
    ablations["sentence_rule_only"] = {
        k: r["internal"][k] for k in ("tp", "fp", "fn", "precision", "recall")}
    ablations["sentence_rule_only"]["paraphrase_coverage"] = r["internal_coverage"].get(
        "submission_03.docx <-> submission_07.docx", 0.0)
    c = copy.copy(cfg)
    c.index_type = "hnsw"
    r = evaluate(c)
    ablations["hnsw_index"] = {k: r["internal"][k] for k in ("tp", "fp", "fn")}
    results["ablations"] = ablations
    h.rechunk(cfg)

    # Template isolation: template sentences marked, and no pair flagged on them alone
    template_docs = manifest["shared_template"]["present_in"]
    marked = {d: sum(s.boilerplate for s in h.subs.docs[d].sentences) for d in template_docs}
    results["template"] = {"template_sentences_marked_per_doc": marked,
                           "non_template_sentences_marked": sum(
                               s.boilerplate for d in h.subs.ok_docs if d.doc_id not in
                               template_docs for s in d.sentences)}

    # Degraded files and document-level checks from the written reports
    summary = json.loads((args.reports_dir / "summary.json").read_text())
    by_id = {r["document_id"]: r for r in summary["results"]}
    results["degraded"] = {d: {"risk": by_id[d]["risk"],
                               "status": next((n["status"] for n in summary["not_evaluated"]
                                               if n["document_id"] == d), "ok")}
                           for d in manifest["degraded"]}
    exp = manifest["expected_risk"]
    risk_rows = [{"document": d, "expected": e, "predicted": by_id[d]["risk"]}
                 for d, e in sorted(exp.items())]
    results["risk"] = {"rows": risk_rows,
                       "accuracy": round(sum(r["expected"] == r["predicted"] for r in risk_rows)
                                         / len(risk_rows), 3)}
    ai_truth = set(manifest["ai_generated"])
    def ai_signal(doc_id: str, key: str):
        report = json.loads((args.reports_dir / "documents" /
                             f"{doc_id.replace('/', '__')}.json").read_text())
        return report["ai_analysis"]["signals"].get(key)

    ai_rows = [{"document": d, "ai_probability": by_id[d]["ai_generated_probability"],
                "perplexity": ai_signal(d, "perplexity"),
                "stock_phrases_per_100w": ai_signal(d, "stock_phrase_per_100w"),
                "is_ai": d in ai_truth} for d in ok_ids]
    ai_pred = {r["document"] for r in ai_rows if r["ai_probability"] >= cfg.risk_ai_flag_pct}
    ai_conf = confusion({frozenset([x]) for x in ai_pred}, {frozenset([x]) for x in ai_truth},
                        {frozenset([x]) for x in ok_ids})
    results["ai"] = {"rows": ai_rows, "threshold": cfg.risk_ai_flag_pct,
                     **{k: ai_conf[k] for k in ("tp", "fp", "fn", "tn", "precision", "recall")},
                     "margin": round(min(r["ai_probability"] for r in ai_rows if r["is_ai"])
                                     - max(r["ai_probability"] for r in ai_rows
                                           if not r["is_ai"]), 1)}

    args.out_dir.mkdir(exist_ok=True)
    (args.out_dir / "results.json").write_text(json.dumps(results, indent=2, default=list)
                                               + "\n")
    (args.out_dir / "results.md").write_text(render(results) + "\n")
    print(render(results))


def _cm_table(c: dict) -> list[str]:
    return ["| | Predicted match | Predicted no match |", "|---|---|---|",
            f"| **Actual match** | TP = {c['tp']} | FN = {c['fn']} |",
            f"| **Actual no match** | FP = {c['fp']} | TN = {c['tn']} |", "",
            f"Precision {c['precision']:.2f}, recall {c['recall']:.2f}, F1 {c['f1']:.2f}.", ""]


def render(r: dict) -> str:
    m = r["main"]
    out = ["# Evaluation results (generated by scripts/evaluate.py)", "",
           "## Internal pair detection (peer + cross-modal)", ""]
    out += _cm_table(m["internal"])
    out += ["| Pair | Relation | Detected | Coverage of the more-copied side |",
            "|---|---|---|---|"]
    out += [f"| {p['a']} / {p['b']} | {p['relation']} | {'yes' if p['detected'] else 'no'} | "
            f"{p['max_coverage_pct'] or 0:.1f}% |" for p in r["peer_pair_detail"]]
    out += ["", "## External pair detection (reference corpus)", ""]
    out += _cm_table(m["external"])
    out += ["Coverage: " + ", ".join(f"{k}: {v:.1f}%" for k, v in
                                     m["external_coverage"].items()), ""]
    pp = r["paraphrase_pair"]
    out += ["## Paraphrase pair: lexical vs semantic (Scenario 2)", "",
            "| Metric (template removed) | Value |", "|---|---|",
            f"| Word Jaccard | {pp['word_jaccard']:.3f} |",
            f"| Character ratio (Levenshtein-like) | {pp['char_ratio_levenshtein_like']:.3f} |",
            f"| Embedding cosine (all-MiniLM-L6-v2) | {pp['embedding_cosine']:.3f} |", ""]
    a = r["ai"]
    out += ["## AI-generated text detection", "",
            f"Threshold {a['threshold']:.0f}%: TP {a['tp']}, FP {a['fp']}, FN {a['fn']}, "
            f"TN {a['tn']} (precision {a['precision']:.2f}, recall {a['recall']:.2f}). "
            f"Margin between lowest AI and highest non-AI score: {a['margin']:.1f} points.", "",
            "| Document | AI probability | distilgpt2 perplexity | Stock phrases / 100 words "
            "| Ground truth |", "|---|---|---|---|---|"]
    out += [f"| {x['document']} | {x['ai_probability']:.1f}% | {x['perplexity']:.1f} | "
            f"{x['stock_phrases_per_100w']:.2f} | {'AI' if x['is_ai'] else 'human-style'} |"
            for x in sorted(a["rows"], key=lambda x: -x["ai_probability"])]
    out += ["", f"## Risk band accuracy: {r['risk']['accuracy'] * 100:.0f}%", "",
            "| Document | Expected | Predicted |", "|---|---|---|"]
    out += [f"| {x['document']} | {x['expected']} | {x['predicted']} |"
            for x in r["risk"]["rows"]]
    out += ["", "## Degraded inputs", "", "| File | Status | Risk |", "|---|---|---|"]
    out += [f"| {d} | {v['status']} | {v['risk']} |" for d, v in r["degraded"].items()]
    t = r["template"]
    out += ["", "## Template isolation (Scenario 4)", "",
            "Template sentences marked per document: " + ", ".join(
                f"{k}: {v}" for k, v in t["template_sentences_marked_per_doc"].items()) + ". "
            f"Sentences wrongly marked as template in other documents: "
            f"{t['non_template_sentences_marked']}.", ""]
    ab = r["ablations"]
    out += ["## Ablations", "", "| Variant | TP | FP | FN | Notes |", "|---|---|---|---|---|",
            f"| Full pipeline | {m['internal']['tp']} | {m['internal']['fp']} | "
            f"{m['internal']['fn']} | |",
            f"| Boilerplate filter off | {ab['no_boilerplate_filter']['tp']} | "
            f"{ab['no_boilerplate_filter']['fp']} | {ab['no_boilerplate_filter']['fn']} | "
            f"FP pairs: {len(ab['no_boilerplate_filter']['false_positives'])} |",
            f"| Sentence rule only (no passage rule) | {ab['sentence_rule_only']['tp']} | "
            f"{ab['sentence_rule_only']['fp']} | {ab['sentence_rule_only']['fn']} | paraphrase "
            f"coverage {ab['sentence_rule_only']['paraphrase_coverage']:.1f}% |",
            f"| HNSW index instead of flat | {ab['hnsw_index']['tp']} | {ab['hnsw_index']['fp']}"
            f" | {ab['hnsw_index']['fn']} | |", "",
            "## Threshold sweep", "",
            "| Chunk tokens | Passage thr | Sentence thr | Int. P | Int. R | Ext. P | Ext. R | "
            "Paraphrase coverage |", "|---|---|---|---|---|---|---|---|"]
    out += [f"| {s['chunk_tokens']} | {s['chunk_match']:.2f} | {s['sentence_match']:.2f} | "
            f"{s['internal_p']:.2f} | {s['internal_r']:.2f} | {s['external_p']:.2f} | "
            f"{s['external_r']:.2f} | {s['paraphrase_coverage']:.1f}% |" for s in r["sweep"]]
    return "\n".join(out)


if __name__ == "__main__":
    main()
