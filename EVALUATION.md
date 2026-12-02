# Evaluation

All numbers below come from `scripts/evaluate.py` (full output in [evaluation/results.md](evaluation/results.md) and `evaluation/results.json`) and `scripts/edge_cases.py`. Reproduce with:

```bash
python run_integrity_check.py && python scripts/evaluate.py && python scripts/edge_cases.py
```

## 1. Method

Ground truth lives in `sample_submissions/dataset_manifest.json`. The pipeline is scored at three levels:

* Pair level, internal: every unordered pair of the 12 readable submissions (66 pairs). A pair is predicted positive if either side has at least one flagged sentence attributed to the other. 3 pairs are true positives by construction: exact copy (PDF to DOCX), paraphrase (DOCX to DOCX), cross-modal (MP4 to PDF).
* Pair level, external: every (submission, reference article) pair (12 x 4 = 48). 1 true positive.
* Document level: AI-generated (2 positives of 12), risk band vs. expected band (15 files), and status for the 3 degraded files.

The thresholds were chosen with the sweep in section 5 on this same dataset. There is no held-out split, so treat these results as a working demonstration on known cases, not an accuracy estimate.

## 2. Results

### Internal pairs (peer + cross-modal)

| | Predicted match | Predicted no match |
|---|---|---|
| **Actual match** | TP = 3 | FN = 0 |
| **Actual no match** | FP = 0 | TN = 63 |

Precision 1.00, recall 1.00.

| Pair | Relation | Coverage (more-copied side) | Evidence |
|---|---|---|---|
| submission_02.pdf / submission_06.docx | exact copy across formats | 100.0% | verbatim, Jaccard 1.00 |
| submission_03.docx / submission_07.docx | paraphrase | 65.0% | passage cosine 0.91, Jaccard 0.26 |
| submission_01.pdf / pitch_13.mp4 | MP4 reads PDF page 2 | 87.7% of the transcript | PDF p.2 para 6 vs 00:00:03 to 00:00:27, cosine 0.92 |

### External pairs

TP 1, FP 0, FN 0, TN 47. submission_08.pdf matches `supply_chain_resilience.md` on 53.8% of its text (2 of its paragraphs are copied). The AI essay on digital payments shares a topic with `digital_payments_small_retail.md` but nothing is flagged, which is the intended behavior.

### Scenario 2: lexical vs. semantic similarity (paraphrase pair, template removed)

| Metric | Value |
|---|---|
| Word Jaccard | 0.266 |
| Character ratio (Levenshtein-style, difflib) | 0.452 |
| Embedding cosine, whole documents | 0.854 |
| Best matched passage cosine | 0.91 |

String metrics would rate this pair as unrelated. The embedding scores are above 0.80.

### AI-generated text (threshold 70%)

TP 2, FP 0, FN 0, TN 10. The lowest AI-sample score is 65 points above the highest non-AI score.

| Document | AI probability | distilgpt2 perplexity | Stock phrases / 100 words | Truth |
|---|---|---|---|---|
| submission_09.docx | 90.5% | 21.2 | 6.15 | AI |
| submission_10.pdf | 87.8% | 21.9 | 5.56 | AI |
| pitch_14.mp4 | 22.6% | 184.9 | 0.00 | human-style |
| pitch_13.mp4 | 14.4% | 146.8 | 0.00 | human-style |
| submission_08.pdf | 12.5% | 89.3 | 0.00 | human-style |
| other 7 documents | 6.0% to 11.4% | 54.9 to 78.1 | 0.00 | human-style |

Read failure case 4 before trusting this table.

### Risk bands: 15/15 match the manifest

HIGH: 02, 03, 06, 07, 08, pitch_13. MEDIUM: 01 (18.2%, the source of the read-aloud paragraph), 09 and 10 (AI likelihood only). LOW: 04, 05, pitch_14. NOT_EVALUATED: 11, 12, pitch_15.

### Degraded and hidden edge cases

| Input | Status | Batch continued |
|---|---|---|
| submission_11.pdf (0 bytes) | `empty_file` | yes |
| submission_12.docx (broken ZIP) | `corrupted` | yes |
| pitch_15.mp4 (no audio stream) | `no_audio_track` | yes |
| MP4 with a silent audio track | `empty_transcript` | yes |
| Truncated MP4 (missing moov atom) | `corrupted` | yes |
| Scanned PDF, no text layer | `no_text` with an OCR hint | yes |
| Password-protected PDF | `corrupted` ("password protected") | yes |
| Legacy `.doc` | `unsupported_format` | yes |
| `Pair Copy UPPER.PDF` (spaces, uppercase extension) | processed, copy found (100%) | yes |
| `nested/pair_src.docx` (subfolder) | processed, copy found (66%) | yes |
| `notes.txt` | processed | yes |

The last 8 rows come from `scripts/edge_cases.py`.

### Scenario 4: template isolation

All 10 sentences of the shared 150-word prompt are marked as template in each of the 7 documents that contain it. 0 sentences are wrongly marked in the other documents. The three original answers that share only the prompt (01 vs 04 vs 05) produce no matches.

## 3. Ablations

| Variant | TP | FP | FN | What it shows |
|---|---|---|---|---|
| Full pipeline | 3 | 0 | 0 | |
| Template filter off | 3 | 19 | 0 | The shared prompt alone links 19 innocent pairs |
| Sentence rule only (passage rule off) | 2 | 0 | 1 | The paraphrase pair is missed completely (0% coverage) |
| HNSW index instead of flat | 3 | 0 | 0 | Approximate search loses nothing at this size |

## 4. Failure analysis

### Failure 1: a collusion ring is treated as template (false negative)

Setup (`scripts/edge_cases.py`): three new submissions each paste the same paragraph from submission_04.docx into otherwise original answers.

| Setting | ring_a | ring_b | ring_c | submission_04 |
|---|---|---|---|---|
| Default (template = sentence in at least 3 docs) | LOW, 0% | LOW, 0% | LOW, 0% | LOW, 0% |
| `--template_file prompt.txt` and `boilerplate_min_docs: 8` | HIGH, 55.6% | HIGH, 58.8% | HIGH, 57.5% | HIGH, 25.4% |

Why: the paragraph now appears in 4 documents, so the frequency rule decides it is institutional boilerplate and removes it before matching. The rule cannot tell "everyone was given this text" from "four people copied the same text".

Fix: use the organizer's prompt as the main template source (`--template_file`) and only treat text as auto-detected template when it appears in a large share of the cohort (for example 2% or more of submissions, not a fixed 3). Passages shared by 3 to 20 documents should be reported as a possible collusion cluster with all members listed instead of being dropped. The second row shows the first part of this fix works.

### Failure 2: paraphrase extent is undercounted

The paraphrase pair is detected, but only 59.6% of submission_07 is flagged, although all of it is paraphrased. The flagged passage covers the first seven sentences. The risk section ("The biggest danger is that the new line eats into existing sales...") is missed. The paraphrase changed the order there: the source names the risk first ("The first major risk is cannibalisation") and the copy leads with a description, so the 128-token chunks fall on different boundaries and the best chunk pair stays under the 0.82 passage threshold. Individual sentence cosines in that section are 0.47 to 0.75, under the 0.88 sentence threshold.

Effect: the file is still HIGH, but a reviewer sees about 60% instead of about 100%.

Fix: once a pair is confirmed, run a second, document-pair-level alignment (for example a monotonic alignment of sentence cosines similar to Smith-Waterman, or a cross-encoder on neighbouring sentences) and extend the passage across lower-scoring sentences that sit between confirmed matches. Lowering the passage threshold to 0.78 does not help: at 128 tokens coverage stays at 65.0%, and at 256 tokens false positives appear (sweep below).

### Failure 3: ASR errors on names and numbers (ambiguous, partly absorbed)

Whisper `base` transcribed pitch_13 as "...for the **riverband** case... the oat milk **startup**... roughly **18** months because **riverband**..." where the PDF says "Riverbend", "start-up" and "eighteen". The Indian-English clip (pitch_14) was transcribed with numerals ("2 hours", "10 villages") where the script had words.

The embedding similarity absorbs this (sentence cosines 0.91 to 1.00), but word Jaccard falls from 1.0 to 0.88. A string-matching tool would weaken here, and a stronger accent, background noise or domain terms would push sentence cosines further down. Both clips are clean TTS audio, so this test is easier than real recordings.

Fix: normalize numbers to digits on both sides before lexical metrics, give Whisper an `initial_prompt` with the case's proper nouns (company names from the prompt), use `small` or `medium` for non-native accents if GPU time allows, and record the ASR log-probability per segment so low-confidence segments are shown to the reviewer.

### Failure 4: the AI detector's result here is optimistic (circularity)

Every text in the dataset, including the "human-style" ones, was written with an LLM. I wrote the human-style samples in a plain, specific student voice and the AI samples in the default LLM register. The stock-phrase list was also written by me. So:

* The stock-phrase signal is 1.0 on both AI samples and 0.0 on all others. It contributes 35% of the score and is partly circular.
* The real separation comes from perplexity (21 to 22 vs. 55 to 185). That is a meaningful signal, but it also flags human writing that is plain and formulaic (template-like answers, non-native writers using textbook phrasing) and misses LLM text that has been prompted to sound casual or lightly edited.
* Burstiness did not separate the classes (0.76 to 1.05 for both groups) and has weight 0.

Fix: calibrate on a labelled set of real student submissions and fresh LLM outputs from several models, report a calibrated probability with an interval, and keep the rule that AI likelihood alone never produces HIGH.

### Failure 5: direction of copying is unknown (ambiguous by design)

submission_02 (the original) and submission_06 (the copy) both score 100% and HIGH. submission_01, whose paragraph was read in pitch_13, is MEDIUM. The pipeline correctly finds the overlap but cannot say who copied whom. Reports show both sides so a reviewer can decide, and submission timestamps or draft history would settle it.

## 5. Threshold sweep (excerpt, sentence threshold 0.88)

| Chunk tokens | Passage threshold | Internal precision | Internal recall | External precision | Paraphrase coverage |
|---|---|---|---|---|---|
| 64 | 0.80 | 0.75 | 1.00 | 1.00 | 46.5% |
| 64 | 0.82 | 1.00 | 1.00 | 1.00 | 35.5% |
| **128** | **0.82** | **1.00** | **1.00** | **1.00** | **65.0%** |
| 128 | 0.85 | 1.00 | 1.00 | 1.00 | 34.7% |
| 256 | 0.80 | 0.60 | 1.00 | 1.00 | 72.8% |
| 256 | 0.82 | 1.00 | 1.00 | 1.00 | 72.8% |

With a sentence threshold of 0.85, external precision drops to 0.50 in every configuration: the AI essay's closing sentence matches the title line of the payments article at 0.87. Chosen setting: 128 tokens, 0.82 passage, 0.88 sentence. 256 tokens covers more of the paraphrase, but chunks that long get truncated by MiniLM on real documents and become false positives as soon as the threshold drops slightly (0.60 precision at 0.80). 128 tokens has the widest band of safe thresholds (0.78 to 0.82 all give 1.00/1.00).

## 6. Trade-offs: models and index vs. compute

| Choice | Picked | Alternatives considered | Why |
|---|---|---|---|
| Embeddings | all-MiniLM-L6-v2 (22M params, 384 dims, 90 MB) | all-mpnet-base-v2 (110M, 768 dims), bge-base, e5-base | About 5x faster on CPU than mpnet and half the index memory per vector. Paraphrase separation was already enough (at 128 tokens, related chunk pairs score 0.82 to 1.00 and unrelated pairs at most 0.77). Downsides: 256 word-piece limit and English only. For multilingual cohorts, paraphrase-multilingual-MiniLM-L12-v2 is the drop-in replacement. |
| Index | FAISS IndexFlatIP (exact) | HNSW, IVF-PQ, Chroma | Exact search costs nothing at hundreds or thousands of vectors and never misses a neighbour, which matters for an integrity decision. HNSW is one config switch away (`index_type: hnsw`) and gives the same results here. Chroma would add a server-style dependency without changing the math. |
| ASR | faster-whisper `base`, int8 | whisper `tiny`, `small`, Vosk | Same Whisper weights through CTranslate2: 14 to 18x real time on one CPU process, 145 MB. `tiny` makes more name errors. `small` is about 3x slower. Vosk is faster but less accurate on proper nouns. |
| AI detector | distilgpt2 perplexity + stylometry | RoBERTa detectors (500 MB), GPT-2 medium perplexity | 82M params run on CPU in under a second per document, and every report shows each signal. Public RoBERTa detectors were trained on GPT-2 output and generalize poorly to current models. |
| Verification | sentence cosine inside retrieved chunk pairs | cross-encoder re-ranking | Reuses embeddings that are already computed (no extra model). A cross-encoder (for example ms-marco-MiniLM) would improve paraphrase extent (failure 2) at roughly 10x the verification cost. |

Total model footprint: about 580 MB on disk. The full sample run takes about 15 s on an Apple M1 CPU, of which about 3 s is model loading.
