# Integrity report: `pitch_13.mp4`

**Overall risk: HIGH**

| Signal | Value |
|---|---|
| Internal peer similarity | 87.7% |
| External (reference) similarity | 0.0% |
| AI-generated likelihood | 14.4% (low confidence) |
| Template text excluded | 0 words |

## Summary

Internal overlap 87.7%: submission_01.pdf (87.7% of text, 1 passage, verbatim). No overlap with the reference corpus. AI-likelihood 14.4% (low confidence); short text (73 words); speech transcript: punctuation and phrasing come from ASR.

## Cross-modal matches (speech vs. written)

| # | Source | Query location | Source location | Cosine | Word Jaccard | Type |
|---|---|---|---|---|---|---|
| 1 | `submission_01.pdf` | 00:00:03 - 00:00:26 | p.2, para 6 | 0.92 | 0.88 | verbatim |

### 1. `submission_01.pdf` (verbatim, cosine 0.92)

**This submission** (00:00:03 - 00:00:26):

> Our recommendation is to acquire the oat milk startup rather than build a range from scratch. Building in-house would take roughly 18 months because riverband has no oat processing line, no supplier contracts for oats, and no brand permission to sell outside dairy. Buying gets the cooperative a working plant, a recipe that already passed consumer tests, and a team that knows the category.

**Source** `submission_01.pdf` (p.2, para 6):

> Our recommendation is to acquire the oat milk start-up rather than build a range from scratch. Building in-house would take roughly eighteen months because Riverbend has no oat processing line, no supplier contracts for oats, and no brand permission to sell outside dairy. Buying gets the cooperative a working plant, a recipe that already passed consumer tests, and a team that knows the category.

## AI-likelihood breakdown

| Signal | Raw value | AI-like score (0 to 1) |
|---|---|---|
| Log-perplexity (distilgpt2) | 4.989 | 0.001 |
| Burstiness (diagnostic only, weight 0) | nan | n/a |
| Sentence length variation | 0.362 | 0.555 |
| Stock LLM phrases per 100 words | 0.000 | 0.092 |

Note: short text (73 words); speech transcript: punctuation and phrasing come from ASR.

