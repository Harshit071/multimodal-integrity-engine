# Integrity report: `submission_01.pdf`

**Overall risk: MEDIUM**

| Signal | Value |
|---|---|
| Internal peer similarity | 18.2% |
| External (reference) similarity | 0.0% |
| AI-generated likelihood | 9.4% (medium confidence) |
| Template text excluded | 137 words |

## Summary

Internal overlap 18.2%: pitch_13.mp4 (18.2% of text, 1 passage, verbatim). No overlap with the reference corpus. AI-likelihood 9.4% (medium confidence). 137 words of shared template text (case prompt, instructions, citations) were excluded before scoring.

## Cross-modal matches (speech vs. written)

| # | Source | Query location | Source location | Cosine | Word Jaccard | Type |
|---|---|---|---|---|---|---|
| 1 | `pitch_13.mp4` | p.2, para 6 | 00:00:03 - 00:00:27 | 0.92 | 0.88 | verbatim |

### 1. `pitch_13.mp4` (verbatim, cosine 0.92)

**This submission** (p.2, para 6):

> Our recommendation is to acquire the oat milk start-up rather than build a range from scratch. Building in-house would take roughly eighteen months because Riverbend has no oat processing line, no supplier contracts for oats, and no brand permission to sell outside dairy. Buying gets the cooperative a working plant, a recipe that already passed consumer tests, and a team that knows the category.

**Source** `pitch_13.mp4` (00:00:03 - 00:00:27):

> Our recommendation is to acquire the oat milk startup rather than build a range from scratch. Building in-house would take roughly 18 months because riverband has no oat processing line, no supplier contracts for oats, and no brand permission to sell outside dairy. Buying gets the cooperative a working plant, a recipe that already passed consumer tests, and a team that knows the category.

## AI-likelihood breakdown

| Signal | Raw value | AI-like score (0 to 1) |
|---|---|---|
| Log-perplexity (distilgpt2) | 4.005 | 0.093 |
| Burstiness (diagnostic only, weight 0) | 1.049 | 0.0 |
| Sentence length variation | 0.558 | 0.098 |
| Stock LLM phrases per 100 words | 0.000 | 0.092 |

## Excluded template text (sample)

- Case Prompt: Riverbend Dairy Cooperative is a farmer-owned cooperative with 4,200 member farms and annual revenue of 310 million dollars.
- Its core products are fresh milk, yogurt and butter sold through 9,000 neighbourhood retailers.
- Over the last three years, volumes have stagnated while plant-based milk brands have grown by 28 percent a year in the cooperative's home market.

