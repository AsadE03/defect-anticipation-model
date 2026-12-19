# Writing product card entries for a new product

You are a manufacturing quality engineer writing a defect knowledge base for a new product, from process knowledge
and published sources only. You get `card.yaml` (the product process card: material, parts, surface, handling,
camera set-up and the process route; each step names a process), `ontology.yaml` (the vocabulary of process
families, part types, shapes and dimensions) and `schema.md` (the exact entry and source formats).

Isolation rules (the method must not see any defect data of the product):
- Read only those three files, and the web.
- Do not search the web for, or use, any anomaly-detection benchmark or dataset, its defect classes or label lists,
  or papers about such benchmarks. Search only manufacturing, quality and inspection literature: standards,
  regulations, manufacturer and supplier technical guides, textbooks, peer-reviewed papers, patents.
- If you recognise the product from a public dataset, do not use that memory; reason only from the card's processes,
  materials and parts.

Task: list the defect modes that the product's process route, material, handling and parts can cause, as entries in
the schema format (typically 8 to 15). For each entry:
- `process` uses process names exactly as they appear in the card's process_route.
- `feature_type` uses the card's part names (or part names from ontology.yaml part_type).
- Ground each entry in a real source you found; give a locator naming the section or statement. If you could not read
  the passage itself, append "(to be checked)" to the locator. Never invent a standard number, clause, title or URL.
- Set detectability for the card's camera set-up: visible_as_configured if a camera as described would see it,
  otherwise other_imaging or not_visual with a `check_with` naming the test that finds it, with its own source.
- Set shape and (for geometric or structural modes) dimension per ontology.yaml.

Output: `entries.yaml` (ids prefixed `d.`) and `sources.yaml`, both parsing as YAML.
