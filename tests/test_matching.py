import numpy as np

from integrity.boilerplate import mark_boilerplate
from integrity.index import VectorIndex
from integrity.models import Block, Document, Modality
from integrity.normalize import blocks_to_sentences
from integrity.pipeline import IntegrityPipeline
from integrity.scoring import risk_level

TEMPLATE = ("Case prompt: assess the plant-based segment for the cooperative board. "
            "Recommend one option and justify it with numbers where possible.")
ORIGINALS = [
    "Our team believes cold storage for hill farmers is the real bottleneck this season. "
    "Solar rooms shared by ten villages would cut tomato losses by a quarter.",
    "We modelled three demand scenarios and found payback beyond seven years in the worst "
    "case. A cooperative paying out most profit cannot carry that risk comfortably.",
    "Retail partners are ageing and four hundred shops closed last year without successors. "
    "A home delivery subscription would give the brand a channel it fully controls.",
]


def test_index_excludes_owner_even_when_it_dominates_top_k():
    idx = VectorIndex(2)
    own = np.tile([[1.0, 0.0]], (20, 1)).astype("float32")
    idx.add(own, ["a"] * 20, list(range(20)))
    idx.add(np.array([[0.6, 0.8]], dtype="float32"), ["b"], ["b0"])
    hits = idx.search(np.array([[1.0, 0.0]], dtype="float32"), k=1, exclude_owner="a")[0]
    assert len(hits) == 1 and idx.owners[hits[0][0]] == "b"
    assert abs(hits[0][1] - 0.6) < 1e-6


def _doc(doc_id: str, text: str) -> Document:
    d = Document(doc_id, doc_id, Modality.TEXT)
    d.sentences = blocks_to_sentences(doc_id, [Block(text, page=1)])
    return d


def test_boilerplate_needs_min_distinct_documents(cfg, embedder):
    # Template in 3 documents: boilerplate. ORIGINALS[1] copied into 2 documents,
    # and repeated twice inside one of them: still only 2 distinct documents.
    docs = [_doc("d0", TEMPLATE + " " + ORIGINALS[0]),
            _doc("d1", TEMPLATE + " " + ORIGINALS[1] + " " + ORIGINALS[1]),
            _doc("d2", TEMPLATE + " " + ORIGINALS[2]),
            _doc("copy", ORIGINALS[1])]
    emb = {d.doc_id: embedder.encode([s.text for s in d.sentences]) for d in docs}
    mark_boilerplate(docs, emb, cfg)
    for d in docs[:3]:
        assert all(s.boilerplate for s in d.sentences[:2])
        assert not any(s.boilerplate for s in d.sentences[2:])
    assert not any(s.boilerplate for s in docs[3].sentences)


def _write(tmp_path, name, text):
    (tmp_path / name).write_text(text, encoding="utf-8")


def test_pipeline_end_to_end_with_template_copy_and_self_exclusion(tmp_path, cfg, embedder):
    for i, body in enumerate(ORIGINALS):
        _write(tmp_path, f"orig_{i}.txt", TEMPLATE + "\n\n" + body)
    _write(tmp_path, "copy_of_0.txt", TEMPLATE + "\n\n" + ORIGINALS[0])
    (tmp_path / "empty.txt").write_bytes(b"")

    pipe = IntegrityPipeline(cfg, embedder=embedder, enable_ai=False)
    results, subs, _ = pipe.run(tmp_path)
    by_id = {r.doc.doc_id: r for r in results}

    assert by_id["empty.txt"].risk == "NOT_EVALUATED"
    assert by_id["copy_of_0.txt"].peer_pct == 100.0
    assert set(by_id["copy_of_0.txt"].pair_overlap) == {"orig_0.txt"}
    assert by_id["orig_0.txt"].risk == "HIGH"
    for i in (1, 2):  # share only the template with others
        r = by_id[f"orig_{i}.txt"]
        assert r.peer_pct == 0.0 and r.risk == "LOW" and r.boilerplate_sentences == 2
    for r in results:  # a document never matches itself
        assert r.doc.doc_id not in r.pair_overlap


def test_risk_bands(cfg):
    assert risk_level(False, 0, 0, 0, cfg) == "NOT_EVALUATED"
    assert risk_level(True, 30, 0, 0, cfg) == "HIGH"
    assert risk_level(True, 0, 10, 0, cfg) == "MEDIUM"
    assert risk_level(True, 0, 0, 95, cfg) == "MEDIUM"  # AI alone never reaches HIGH
    assert risk_level(True, 2, 1, 20, cfg) == "LOW"
