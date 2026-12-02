# Multimodal Submission Integrity Engine

A Python pipeline that reads PDF, DOCX and MP4 submissions, finds copied or paraphrased content between them and against a reference corpus, estimates how likely each text is to be AI-generated, and writes an evidence-backed report for every file. Each flagged passage comes with the exact sentences on both sides, page numbers or video timestamps, and similarity scores.

```
python run_integrity_check.py --input_dir ./sample_submissions --output_dir ./reports
```

Results on the included 15-file dataset (details in [EVALUATION.md](EVALUATION.md)):

| Check | Result |
|---|---|
| Internal pairs (exact copy, paraphrase, MP4 to PDF) | 3/3 found, 0 false positives across 66 pairs |
| External (reference corpus) copy | 1/1 found, 0 false positives across 48 pairs |
| AI-generated documents (threshold 70%) | 2/2 found, 0 false positives |
| Risk band vs. ground truth | 15/15 |
| Corrupted / empty / silent files | 3/3 flagged, batch continues |
| Runtime, 15 files on an Apple M1 CPU | about 15 s including model loading |

The dataset is small and I built it myself, so these numbers show the pipeline works as designed. They do not estimate real-world accuracy. EVALUATION.md covers the failure cases.

---

## 1. Setup

Requirements: Python 3.11+ (tested on 3.11.5; the pinned numpy, torch, transformers and PyMuPDF releases need 3.11), `ffmpeg`/`ffprobe` on PATH (for MP4), about 1.5 GB of disk for packages and 580 MB for models. CPU only; no GPU or paid API needed.

```bash
./setup.sh                    # creates .venv, installs requirements, downloads the 3 models
# if your default python3 is older than 3.11:  PYTHON=python3.11 ./setup.sh
source .venv/bin/activate
python run_integrity_check.py --input_dir ./sample_submissions --output_dir ./reports
```

Other commands:

```bash
python -m pytest                     # 20 tests; the MP4 test uses the cached Whisper model
python scripts/evaluate.py           # metrics, sweep, ablations -> evaluation/results.md
python scripts/edge_cases.py         # hidden edge cases + collusion-ring experiment
python scripts/build_dataset.py      # regenerate sample_submissions/ (needs macOS `say` or espeak-ng)
python run_integrity_check.py --help # --reference_dir, --template_file, --config, --no_ai
```

Note: on macOS, PyTorch and FAISS each bundle an OpenMP runtime. `integrity/__init__.py` sets `KMP_DUPLICATE_LIB_OK=TRUE` and `OMP_NUM_THREADS=1` so that loading both does not crash the process (it exits with code 139 without this).

## 2. Output

```
reports/
  summary.md                 batch table, skipped files, peer overlap matrix
  summary.json               same data, machine readable
  peer_overlap_matrix.csv    % of row document matched in column document
  documents/<file>.json      per-file report (schema below)
  documents/<file>.md        per-file report for reviewers
```

Every JSON report contains the fields from the brief's schema (`document_id`, `total_integrity_risk`, `scores`, `peer_matches`, `multimodal_matches`, `explanations`) plus `external_matches`, `ai_analysis`, `boilerplate`, `status` and `metadata`. A trimmed real example from `reports/documents/submission_01.pdf.json`:

```json
{
  "document_id": "submission_01.pdf",
  "total_integrity_risk": "MEDIUM",
  "scores": {"peer_similarity_percentage": 18.2, "external_similarity_percentage": 0.0,
             "ai_generated_probability": 9.4},
  "multimodal_matches": [{
    "matched_file": "pitch_13.mp4",
    "similarity_score": 0.92,
    "match_type": "verbatim",
    "lexical_overlap": {"jaccard": 0.879, "char_ratio": 0.984},
    "query_passage": "Our recommendation is to acquire the oat milk start-up rather than build ...",
    "matched_passage": "Our recommendation is to acquire the oat milk startup rather than build ...",
    "location": {"query_page": 2, "query_paragraph": 6,
                 "matched_timestamp": "00:00:03 - 00:00:27"},
    "sentence_alignments": [{"query_sentence": "...", "matched_sentence": "...", "cosine": 0.974}]
  }],
  "explanations": "Internal overlap 18.2%: pitch_13.mp4 (18.2% of text, 1 passage, verbatim). ..."
}
```

The Markdown report puts the risk, the four numbers and a one-paragraph explanation at the top, then each match as a pair of quoted passages with locations. For paraphrases it adds a sentence-by-sentence alignment table with cosine and word overlap, so a reviewer can confirm a claim by reading two short quotes and jumping to one page or timestamp.

`peer_matches` are matches between files of the same kind (written vs. written, spoken vs. spoken). `multimodal_matches` are written vs. spoken. Both count toward the peer percentage.

## 3. How it works

```
 files ─► extract ─► clean + split ─► embed sentences ─► mark template ─► chunk ─► embed chunks ─► FAISS
          PDF: PyMuPDF   NFKC, ligatures,   all-MiniLM-L6-v2   sentence in >=3       128 tokens,        IndexFlatIP
          DOCX: python-  hyphen joins,                         docs at cos >=0.92    1-sentence         (cosine)
                docx     sentence splitter                                           overlap
          MP4: ffmpeg +
               Whisper
                                                                                           │
   report ◄── risk band ◄── AI likelihood (distilgpt2) ◄── coverage % ◄── verify sentences ◄┘ retrieve top-k
```

### 3.1 Ingestion and normalization (`integrity/extractors/`, `integrity/normalize.py`)

| Format | Method | Location kept |
|---|---|---|
| PDF | PyMuPDF text blocks with positions. Lines in the top/bottom 9% of a page that repeat on at least half the pages, or that look like page numbers, are removed as running headers/footers. | page, paragraph |
| DOCX | Body paragraphs and tables in reading order via python-docx. Section headers/footers are skipped. Page comes from page breaks when the file has them, otherwise it is estimated at 450 words per page and marked `page_estimated`. | page (exact or estimated), paragraph |
| MP4 and other media | `ffprobe` checks for an audio stream, `ffmpeg` extracts 16 kHz mono WAV, faster-whisper `base` (int8, VAD on) transcribes. Segments are joined and re-split into sentences, and each sentence gets a start/end time by interpolating character offsets inside the Whisper segments. | start/end seconds |
| TXT/MD | Paragraph split. Used for the reference corpus. | paragraph |

Cleaning applies NFKC (fixes `ﬁ` ligatures from PDFs), straight quotes, hyphenated line-break joins and whitespace collapsing. Sentences are split with a rule-based splitter that knows common abbreviations.

Failures never stop the batch. Each file gets a status and a reason, and still gets a report:

| Status | Trigger |
|---|---|
| `empty_file` | 0 bytes |
| `corrupted` | parser error, broken ZIP, unreadable or truncated media, password-protected PDF |
| `no_text` | PDF with no text layer (scanned) |
| `no_audio_track` | video without an audio stream |
| `empty_transcript` | audio present but VAD finds no speech |
| `insufficient_text` | fewer than 15 words |
| `unsupported_format` | e.g. legacy `.doc` |

### 3.2 Template and boilerplate handling (`integrity/boilerplate.py`)

Case competitions reuse the same prompt, questions and required citations. A sentence is marked as template when a near-identical sentence (cosine ≥ 0.92) appears in at least 3 different submissions. Template sentences are removed before chunking and are not counted in any percentage. They are listed separately in each report. If the organizer provides the official prompt, `--template_file prompt.txt` marks matching sentences directly.

Copying between two students is not affected because it involves only two documents. Without this step, the 150-word shared prompt produces 19 false-positive pairs on the sample set (see ablations).

### 3.3 Chunking

Chunks are groups of whole consecutive sentences up to 128 tokens (counted with the embedding model's own tokenizer), with one sentence of overlap. Two reasons for deviating from the brief's 200 to 400 token example:

1. `all-MiniLM-L6-v2` truncates input at 256 word pieces and was trained on 128-token inputs. A 400-token chunk would be silently cut in half.
2. Copying usually happens at paragraph scale (60 to 120 words). The sweep in EVALUATION.md shows 256-token chunks cause false positives at lower thresholds, and 64-token chunks lose paraphrase recall.

Because chunks never split sentences, every match maps back to exact sentences and therefore to exact pages or timestamps.

### 3.4 Indexing and peer matching (`integrity/index.py`, `integrity/matching.py`)

Embeddings are L2-normalized, so the FAISS inner-product index (`IndexFlatIP`) returns cosine similarity. `index_type: hnsw` switches to `IndexHNSWFlat` for large corpora.

Matching is retrieve-then-verify:

1. Retrieve. Each chunk of document D searches the index for its top 8 neighbours. Self-matches are excluded by owner: the search over-fetches by the number of chunks D owns and drops D's own rows, so D always gets 8 foreign neighbours (tested in `tests/test_matching.py`).
2. Verify. For each candidate chunk pair with cosine ≥ 0.55, the sentences inside the two chunks are compared. A query sentence is flagged if
   * (a) its best source sentence has cosine ≥ 0.88 (a copied or lightly edited sentence), or
   * (b) the chunk pair has cosine ≥ 0.82 and the sentence still has cosine ≥ 0.55 to some sentence in the source chunk. This catches restructured paraphrases, where meaning matches at paragraph level but no single sentence pair scores highly. On the paraphrased pair, individual sentence cosines are 0.61 to 0.87 while the chunk cosine is 0.85.
3. Score. `peer_similarity_percentage` = words in flagged sentences / words in all scorable sentences (non-template, 5+ words). The same is computed per source file for the overlap matrix.
4. Explain. Flagged sentences are grouped into contiguous passages per source. Each passage reports the cosine of the two joined passages, word Jaccard and a character-level ratio (a Levenshtein-style measure). It is labelled `verbatim` (Jaccard ≥ 0.8), `near_verbatim` (≥ 0.5) or `paraphrase`. The paraphrase in the sample set scores cosine 0.91 with Jaccard 0.26, which is Scenario 2.

### 3.5 External similarity (`reference_corpus/`)

The reference corpus stands in for the web: a folder of `.md`/`.txt`/`.pdf`/`.docx` sources (here, four synthetic encyclopedia-style articles). It goes through the same extraction and chunking, gets its own FAISS index, and uses the same verify rules. Swapping in a Wikipedia dump or the output of a search API means filling this folder or index. No paid APIs are used.

### 3.6 AI-generated likelihood (`integrity/ai_detect.py`)

A heuristic with fixed constants, no training, and a per-signal breakdown in every report:

| Signal | Why it helps | Weight |
|---|---|---|
| Perplexity under distilgpt2 | LLM text is predictable: 21 to 22 on the AI samples vs. 55 to 185 on the others | 0.45 |
| Sentence length variation (std/mean) | LLM sentences are uniform in length | 0.20 |
| Stock LLM phrases per 100 words ("it is important to note", "holistic", ...) | Common LLM phrasing | 0.35 |
| Burstiness (std of per-sentence log-perplexity) | Reported only. It did not separate the classes on this data | 0 |

Each signal goes through a logistic function to give a 0 to 1 score, and the weighted mean is the probability. Confidence is `low` for texts under 80 words and for all speech transcripts (ASR decides punctuation and phrasing). I chose this over a RoBERTa detector because the public ones (e.g. `roberta-base-openai-detector`) were trained on GPT-2 output and are known to do poorly on current models, and they cost 500 MB with no explanation of their output.

### 3.7 Risk banding (`integrity/scoring.py`)

| Band | Rule |
|---|---|
| HIGH | peer or external similarity ≥ 25% |
| MEDIUM | similarity ≥ 8%, or AI likelihood ≥ 70% |
| LOW | otherwise |
| NOT_EVALUATED | file could not be read |

AI likelihood alone can raise a file to MEDIUM but never to HIGH. A perplexity heuristic is not evidence that justifies a penalty without a person reading the text, and the report says so when it is the only reason for the flag.

## 4. Scaling to 10,000 submissions

### 4.1 Load assumptions

One challenge receives 10,000 submissions: about 7,000 written (2,500 words each) and 3,000 videos (5 minutes each, about 250 hours of audio). That is roughly 1.2M sentences and 300k chunks.

| Stage | Work | Hardware choice | Estimated time |
|---|---|---|---|
| PDF/DOCX parsing | 7,000 files, 50 to 200 ms each (measured) | CPU workers | 6 to 25 CPU-minutes |
| ASR | 250 h of audio | GPU. faster-whisper `base` runs at 14 to 18x real time on one M1 CPU process (measured here); batched on an L4 GPU it is 100x+ | about 15 CPU-worker-hours, or 2 to 3 GPU-hours |
| Embeddings | ~1.5M sentences + chunks | GPU (MiniLM does several thousand short texts/s on a T4) | 5 to 10 min |
| Perplexity | ~33M tokens | GPU | 15 to 30 min |
| Matching | 300k chunk queries | CPU workers with a shared index | minutes |

ASR is the main cost and latency driver, so it gets its own GPU pool. Everything else can share CPU workers plus a small GPU embedding service.

### 4.2 Architecture

```
upload ─► object storage (S3/GCS) ─► event ─► queue (SQS / Redis Streams / Kafka)
                                                  │
          ┌───────────────────────────────────────┼───────────────────────────┐
          ▼                                       ▼                           ▼
  extract-text workers (CPU)        transcribe workers (GPU, faster-whisper)  dead-letter queue
          └──────────────► embed service (GPU, batched) ◄──────────┘          (bad files, retries)
                                     │
                       vector store + Postgres (metadata, status, reports)
                                     │
                     match + verify workers (CPU) ─► report writer ─► reviewer UI / API
```

* Work moves through stages on queues with idempotent workers keyed by the file's SHA-256. Re-uploads and retries reuse cached text and embeddings, and the cache key includes the model version.
* Per-file timeouts and a dead-letter queue replace the in-process try/except used in the prototype. Status codes stay the same.
* Matching is incremental. A new submission queries the existing index and is then added, so each file costs one top-k search instead of an all-pairs recomputation. When it matches an older submission, that older file's report is re-queued so both sides show the match.

### 4.3 Vector storage and index choice

* Per challenge: 300k chunks × 384 dims × 4 bytes ≈ 460 MB. Exact search (FAISS `IndexFlatIP`, on GPU if available) fits in memory and an all-vs-all pass costs about 3.5e13 FLOPs, under a minute on one GPU. At this size exact search is affordable, and it avoids approximate-search misses on an integrity decision.
* Across challenges and years (for example 500k submissions, 15M chunks ≈ 23 GB float32): switch to HNSW (`M=32`, `efSearch` 128 to 256), with recall above 0.95 and millisecond queries, or IVF-PQ when memory matters (48-byte codes ≈ 720 MB). Store in Qdrant or Milvus with payload filters on `challenge_id`, `modality`, `team_id`, `submitted_at`. pgvector is fine up to a few million vectors if the team already runs Postgres. The ablation in EVALUATION.md shows HNSW gives the same result as flat on the sample set.
* The sentence-level index used for template detection (1.2M vectors) can be replaced by exact hashing of normalized sentences plus MinHash LSH for near-duplicates. That needs much less memory and catches the same repeated prompt text.

### 4.4 Bottlenecks, cost and latency

* Throughput: ASR first, then embeddings and perplexity. All three batch well on GPU. Parsing and matching are cheap.
* Cost: about 3 to 4 GPU-hours per 10k-submission challenge on an on-demand L4/T4 class GPU, roughly 3 to 5 USD at typical cloud prices, plus a small CPU fleet. Storage is a few GB per challenge.
* Latency: a written submission on warm workers finishes in a few seconds. A video takes about its duration divided by the ASR speed-up. Model loading (about 3 s here) only happens once per long-lived worker.
* Quality at scale: the fixed "3 documents" template rule should become a share of the cohort (e.g. a sentence in at least 2% of submissions) plus an organizer-supplied template registry. Clusters of 3 to 20 documents that share a passage should be reported as possible collusion rather than discarded (see failure case 1 in EVALUATION.md). Thresholds should be re-checked on a labelled sample from each new challenge, and score distributions monitored for drift.

## 5. Assumptions

1. Each file is an independent submission from a different team. In production, files from the same team (e.g. a PDF plus its own pitch video) would be grouped and excluded from matching each other, using the same owner filter that excludes self-matches.
2. The peer percentage measures how much of this document appears elsewhere. It does not say who copied whom. Both sides of a copy are flagged. Ordering by submission time would resolve direction and is not available in the brief.
3. `peer_matches` covers same-kind files (written vs. written, spoken vs. spoken) and `multimodal_matches` covers written vs. spoken. Both feed `peer_similarity_percentage`.
4. "Web" similarity uses a local reference corpus, as the brief allows. No live web search is made.
5. Sentences shorter than 5 words (headings, "Thank you.") are excluded from scoring.
6. DOCX has no fixed pages. Page numbers are estimated unless the file contains page breaks, and the report says when they are estimated.
7. Media longer than 10 minutes is truncated (`max_media_seconds`) for the prototype.
8. Thresholds were chosen on the sample set (see the sweep). There is no separate held-out set, so they need re-validation on real data.

## 6. Dataset

`sample_submissions/` holds 15 files (6 PDF, 6 DOCX, 3 MP4) and `dataset_manifest.json` with the ground truth. All text is synthetic. `scripts/dataset_content.py` contains every source text and `scripts/build_dataset.py` renders them.

| File | Role |
|---|---|
| submission_01.pdf | Original, 3 pages with running header and "Page n of 3" footer. Page 2 paragraph is read aloud in pitch_13 |
| submission_02.pdf | Original. Copied word for word as submission_06.docx |
| submission_03.docx | Original. Paraphrased as submission_07.docx |
| submission_04.docx, submission_05.pdf | Original answers to the same case (false-positive controls) |
| submission_06.docx | Exact copy of submission_02.pdf (cross-format) |
| submission_07.docx | Synonym and restructure paraphrase of submission_03.docx |
| submission_08.pdf | Two paragraphs copied from reference_corpus/supply_chain_resilience.md |
| submission_09.docx, submission_10.pdf | LLM-generated essays on other topics |
| submission_11.pdf | 0-byte file |
| submission_12.docx | Corrupted ZIP container |
| pitch_13.mp4 | 30 s, British English TTS reading submission_01 page 2 |
| pitch_14.mp4 | 21 s, Indian English TTS, original content |
| pitch_15.mp4 | 12 s video with no audio track |

Submissions 01 to 07 all start with the same 150-word case prompt (Scenario 4).

## 7. Project layout

```
run_integrity_check.py      CLI entry point
config.yaml                 thresholds and model names (overrides integrity/config.py)
integrity/
  extractors/               pdf.py, word.py, media.py, text.py, dispatch + error statuses
  normalize.py              cleaning, sentence splitting, timestamp mapping
  boilerplate.py            shared template detection
  chunking.py               sentence-aligned token-budget chunks
  embeddings.py             SentenceTransformer wrapper (+ hashing embedder for tests)
  index.py                  FAISS index with owner-aware self-exclusion
  matching.py               retrieve, verify, coverage, passages, lexical metrics
  ai_detect.py              perplexity / stylometric AI-likelihood
  scoring.py                risk bands and explanations
  pipeline.py               orchestration
  report.py                 JSON, Markdown, summary matrix
scripts/                    build_dataset.py, dataset_content.py, download_models.py,
                            evaluate.py, edge_cases.py
tests/                      pytest suite
reference_corpus/           local "web" knowledge base
sample_submissions/         dataset + dataset_manifest.json
reports/                    output of the run above
evaluation/                 output of scripts/evaluate.py
```

## 8. AI assistance disclosure

As permitted by the assessment rules, I used an AI coding assistant while building this project: for writing code, generating the synthetic dataset texts (including the two deliberately AI-generated samples), running the threshold experiments, writing tests and drafting documentation. I reviewed the outputs, reproduced every result locally, and tested a clean install, which is how the PyAV / faster-whisper incompatibility was found and fixed. Every reported number comes from running the code in this repository, and the evaluation scripts reproduce them. I can explain the design decisions and code in a technical discussion.
