# Integrity report: `submission_07.docx`

**Overall risk: HIGH**

| Signal | Value |
|---|---|
| Internal peer similarity | 59.6% |
| External (reference) similarity | 0.0% |
| AI-generated likelihood | 11.4% (medium confidence) |
| Template text excluded | 137 words |

## Summary

Internal overlap 59.6%: submission_03.docx (59.6% of text, 1 passage, paraphrase). No overlap with the reference corpus. AI-likelihood 11.4% (medium confidence). 137 words of shared template text (case prompt, instructions, citations) were excluded before scoring.

## Peer matches

| # | Source | Query location | Source location | Cosine | Word Jaccard | Type |
|---|---|---|---|---|---|---|
| 1 | `submission_03.docx` | p.~1, para 3-5 | p.~1, para 3-5 | 0.91 | 0.26 | paraphrase |

### 1. `submission_03.docx` (paraphrase, cosine 0.91)

**This submission** (p.~1, para 3-5):

> What makes the plant-based category appealing is mostly the profile of its customers. When we questioned about sixty people leaving two large grocery stores, those purchasing oat or almond drinks turned out to be younger, better paid, and quick to change labels. Because loyalty to any one label is low, a familiar regional brand such as Riverbend could gain ground fast provided the drink tastes good. Our advice is that Riverbend should hold on to its milk business and expand into high-end dairy as the first step. Milk from grass-fed cows, A2 milk and yogurt rich in protein can command prices 30 to 40 percent higher while relying on the current factories, delivery fleet and farmer base. Doing this shields the income of members as the firm figures out how to promote upmarket goods. Moving into plant-based drinks ought to be the second phase, around twenty-four months afterwards, when the company has built up its premium marketing abilities.

**Source** `submission_03.docx` (p.~1, para 3-5):

> The plant-based segment is attractive mainly because of who buys it. Our survey of 60 shoppers outside two supermarkets found that buyers of oat and almond milk are younger, earn more, and switch brands often. Brand loyalty is weak, so a trusted local name like Riverbend can win share quickly if the product tastes right. We advise Riverbend to keep its dairy core and move into premium dairy first. Grass-fed milk, A2 milk and high-protein yogurt can be sold at a 30 to 40 percent price premium using the existing plants, the existing trucks and the existing farmers. This protects members' income while the company learns how to market a premium product. Plant-based products should come second, two years later, once Riverbend has premium marketing skills.

Sentence alignment:

| This submission | Source | Cosine | Jaccard |
|---|---|---|---|
| What makes the plant-based category appealing is mostly the profile of its customers. | The plant-based segment is attractive mainly because of who buys it. | 0.77 | 0.25 |
| When we questioned about sixty people leaving two large grocery stores, those purchasing oat or almond drinks turned out to be younger, better paid, and quick to change labels. | Our survey of 60 shoppers outside two supermarkets found that buyers of oat and almond milk are younger, earn more, and switch brands often. | 0.68 | 0.11 |
| Because loyalty to any one label is low, a familiar regional brand such as Riverbend could gain ground fast provided the drink tastes good. | Brand loyalty is weak, so a trusted local name like Riverbend can win share quickly if the product tastes right. | 0.77 | 0.19 |
| Our advice is that Riverbend should hold on to its milk business and expand into high-end dairy as the first step. | We advise Riverbend to keep its dairy core and move into premium dairy first. | 0.87 | 0.25 |
| Milk from grass-fed cows, A2 milk and yogurt rich in protein can command prices 30 to 40 percent higher while relying on the current factories, delivery fleet and farmer base. | Grass-fed milk, A2 milk and high-protein yogurt can be sold at a 30 to 40 percent price premium using the existing plants, the existing trucks and the existing farmers. | 0.86 | 0.32 |
| Doing this shields the income of members as the firm figures out how to promote upmarket goods. | This protects members' income while the company learns how to market a premium product. | 0.65 | 0.25 |
| Moving into plant-based drinks ought to be the second phase, around twenty-four months afterwards, when the company has built up its premium marketing abilities. | Plant-based products should come second, two years later, once Riverbend has premium marketing skills. | 0.61 | 0.18 |

## AI-likelihood breakdown

| Signal | Raw value | AI-like score (0 to 1) |
|---|---|---|
| Log-perplexity (distilgpt2) | 4.264 | 0.027 |
| Burstiness (diagnostic only, weight 0) | 0.675 | 0.04 |
| Sentence length variation | 0.431 | 0.345 |
| Stock LLM phrases per 100 words | 0.000 | 0.092 |

## Excluded template text (sample)

- Case Prompt: Riverbend Dairy Cooperative is a farmer-owned cooperative with 4,200 member farms and annual revenue of 310 million dollars.
- Its core products are fresh milk, yogurt and butter sold through 9,000 neighbourhood retailers.
- Over the last three years, volumes have stagnated while plant-based milk brands have grown by 28 percent a year in the cooperative's home market.

