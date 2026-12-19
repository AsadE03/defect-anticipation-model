# Process-family knowledge base

Defects come from how a thing is made. Here each defect mode is written once, under its process family, for no
particular product; a product reaches it through the processes on its card (`vocabulary.yaml` aliases map the
existing cards' process names to the family vocabulary).

Protocol: written by writer agents that see only `brief.md`, `vocabulary.yaml` and the ontology's shapes and part
types: no product cards, no benchmark names or labels. Loaded with `anticipate.learn.load_family()`.

Test: the same top-10 lists and matching as `scripts/blind_comparison.py` and `scripts/transfer_test.py`, with
(a) the family knowledge base alone, (b) family + per-product blind entries, against the per-product blind base and
MIRAGE; and a family ablation: coverage on each product as the families on its route are removed one by one.
Status: scaffold only (2026-12-04); entries not yet written.
