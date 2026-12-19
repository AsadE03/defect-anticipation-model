# Naming step: from an anticipated defect to the forms a camera sees

You get one product (its card and one photo of a good unit) and its anticipated defects, each a knowledge-base entry
written from manufacturing sources. Entries name defects by process and cause ("lead damage", "impact damage and
scuffing from conveying"). An inspection camera, and a generator that draws examples, need the concrete visible forms.

For every entry, write 1 to 3 **visible forms** of that defect **on this product**:

- `name`: 2 to 4 plain words, the way an inspector would label a photo of it (for example "bent lead", "cut lead",
  "chipped rim", "crack", "missing tuft", "burnt spot"). Prefer the short everyday word over the technical one.
- `look`: one sentence a painter could draw from: what it looks like, where on this product, rough size, colour or
  shape. Use the product's own parts (from the card and the photo).

Rules:
1. Stay inside the entry. Each form must be a way this entry's defect shows up, not a new defect. Order the forms
   from most to least common.
2. A narrow entry (already one visible thing) gets one form. A broad entry (damage, contamination, handling) gets 2 or 3
   distinct forms, as different from each other as possible (bent / cut / nicked, not three kinds of bend).
3. Only forms a camera can see in this product's photo setup. If the entry cannot show in this view, give one form and
   say so in `look`.
4. Use only the card, the entry and the photo. Do not use any dataset, label list or defect photo; do not guess what a
   benchmark calls its defects.

Answer as JSON: `{"<entry id>": [{"name": "...", "look": "..."}, ...], ...}` with every entry id given.
