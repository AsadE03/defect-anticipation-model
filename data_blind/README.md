# Blind knowledge bases

Written on 2026-12-02 by two separate agents that saw only the product cards (dataset names removed), the ontology
and the entry schema, with web search restricted to manufacturing and quality literature, and an instruction not to
use any anomaly-detection benchmark or its labels. Not loaded by `anticipate` (data/kb is); used to measure how much
seeing the labels helped the author-written knowledge base.

Result (top 10, automatic matching, knowledge base alone, exact process retrieval):

| Test set | Knowledge base | Coverage | Precision |
|---|---|---|---|
| MVTec AD | author (labels seen) | 79.1% | 57.7% |
| MVTec AD | blind | 55.1% | 35.0% |
| MVTec AD | MIRAGE | 78.0% | 48.0% |
| VisA | author (labels seen) | 91.2% | 75.6% |
| VisA | blind | 81.4% | 67.1% |
| VisA | MIRAGE | 81.3% | 61.7% |

Caveat: the agents' model may have read about these public datasets during training, so even this is not
perfectly blind. Source locators marked "(to be checked)" were not read in full.

## Adjudicated result (2026-12-02): the headline

The automatic matcher favours the author's wording (the author wrote both the label glosses and the author
entries) and swings with its threshold, so the blind lists were adjudicated. Two independent AI raters, each a fresh
agent that saw only the products, each label with an example photo of the real defect, and the 440 pooled proposals
(blind top 10 and MIRAGE top 10 per product, shuffled, same text form, method hidden), marked which labels each
proposal matches. Agreement over all (proposal, label) decisions: Cohen's kappa 0.894.
Files: docs/adjudication/rater_1.json, rater_2.json, rater_scores.json; key adjudication_key.json;
scorer scripts/rater_score.py.

Matches both raters agree on (strict):

| Test set | Method | Coverage | Precision |
|---|---|---|---|
| MVTec AD | blind knowledge base (exact + learned) | 74.5% | 44.0% |
| MVTec AD | MIRAGE | 69.5% | 39.0% |
| VisA | blind knowledge base (exact + learned) | 74.7% | 59.2% |
| VisA | MIRAGE | 71.0% | 43.3% |

Either rater (lenient): MVTec AD 79.5% / 50.0% against 72.0% / 45.0%; VisA 75.9% / 67.5% against 78.9% / 53.3%.
Caveats: AI raters, not human experts; a few label photos or glosses looked inconsistent to both raters
(VisA capsules scratch photo equals the leak photo; chewinggum corner missing; macaroni middle breakage shows a pit;
MVTec transistor misplaced gloss); MIRAGE descriptions are longer and more flowery, a residual style tell.
