from integrity.chunking import build_chunks
from integrity.models import Block, Document, Modality
from integrity.normalize import blocks_to_sentences, clean_text, split_sentences


def test_clean_text_fixes_ligatures_quotes_and_hyphenation():
    assert clean_text("a ﬁne  “day”") == 'a fine "day"'
    assert clean_text("supply-\nchain risk") == "supplychain risk"
    assert clean_text("one\n\ntwo\tthree") == "one two three"


def test_split_sentences_respects_abbreviations():
    text = "Costs fell, e.g. freight. Dr. Rao agreed. Margins rose 4.2% in Q3! Next step?"
    assert split_sentences(text) == [
        "Costs fell, e.g. freight.", "Dr. Rao agreed.", "Margins rose 4.2% in Q3!", "Next step?"]


def test_asr_sentences_are_rejoined_across_segments_with_timestamps():
    blocks = [Block("Our plan is to acquire the", start=0.0, end=2.0),
              Block("start-up. Building takes too long.", start=2.0, end=6.0)]
    sents = blocks_to_sentences("v.mp4", blocks)
    assert [s.text for s in sents] == ["Our plan is to acquire the start-up.",
                                       "Building takes too long."]
    assert sents[0].start == 0.0 and 2.0 < sents[0].end < 4.0
    assert sents[1].end == 6.0


def test_page_metadata_is_preserved():
    sents = blocks_to_sentences("d.pdf", [Block("First. Second.", page=2, paragraph=5)])
    assert all(s.page == 2 and s.paragraph == 5 for s in sents)


def _doc(n: int) -> Document:
    text = " ".join(f"Sentence number {i} has exactly seven words." for i in range(n))
    d = Document("d", "d.txt", Modality.TEXT)
    d.sentences = blocks_to_sentences("d", [Block(text)])
    return d


def test_chunks_respect_budget_and_overlap():
    d = _doc(10)
    chunks = build_chunks(d, lambda t: len(t.split()), max_tokens=21, overlap_sentences=1)
    assert all(len(c.sentence_ids) == 3 for c in chunks[:-1])
    for a, b in zip(chunks, chunks[1:]):
        assert a.sentence_ids[-1] == b.sentence_ids[0]  # one-sentence overlap
    covered = {i for c in chunks for i in c.sentence_ids}
    assert covered == set(range(10))


def test_chunks_skip_boilerplate_and_keep_oversized_sentence():
    d = _doc(4)
    d.sentences[0].boilerplate = True
    chunks = build_chunks(d, lambda t: len(t.split()), max_tokens=3, overlap_sentences=1)
    assert 0 not in {i for c in chunks for i in c.sentence_ids}
    assert all(len(c.sentence_ids) == 1 for c in chunks)
