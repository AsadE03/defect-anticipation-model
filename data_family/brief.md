# Brief for a family-knowledge-base writer (identical for every writer)

You are a manufacturing quality engineer writing a reference of the defects each manufacturing process family
causes. You write for **no particular product**: a later user will look up any product by the processes that make
it. You are given one or more families from `data_family/vocabulary.yaml` (family name, its processes, its material
groups) and the entry format below.

Rules
1. Product-neutral. Describe how the defect looks on any part made this way ("thin raised fin along the parting
   line"), not on one product. `examples` lists kinds of products the literature reports it on.
2. Sources: standards, regulations, handbooks, peer-reviewed papers, manufacturers' troubleshooting guides. Every
   entry cites one, with a locator (section, heading or statement). Only cite what you actually opened or found.
3. Do NOT use anomaly-detection benchmarks or anything built from them (MVTec, VisA, MIRAGE, Real-IAD, MPDD, BTAD,
   DAGM, KolektorSDD or papers evaluated on them), and do not look up how such datasets label defects.
4. 10 to 20 modes per family, the most common first; cover what a camera can see and what it cannot.
5. `process`: the family's processes (from the vocabulary, exact spelling) that cause it; all of them if generic.
6. `materials`: only if narrower than the family's material groups (for example [glass]).
7. `feature_type`: generic part types from this list: surface, edge, thread, lead, joint, marking, opening, base,
   protrusion, fibre, insulation, arrangement, shank, whole.
8. `detectability`: for a fixed camera above the part with diffuse light. Not visible that way -> other_imaging (say
   which in check_with) or not_visual (a measurement or test in check_with).
9. `shape`: line, spot, edge, area, marking, geometric, structural or none (see data/ontology.yaml shapes).

Entry format (YAML list), file `data_family/kb/<family, spaces as _>.yaml`:
  - id: fam.<family_short>.<mode_short>
    process: [<vocabulary processes>]
    materials: [<material groups>]        # optional
    mode: <defect mode name>
    synonyms: [<other industry names>]
    feature_type: [<generic part types>]
    mechanism: <how the process causes it, one sentence>
    visual_descriptors: <what a camera sees, plain words, one line, product-neutral>
    render_class: <local_surface | geometric | structural | photometric | marking | not_visual>
    detectability: <visible_as_configured | other_imaging | not_visual>
    shape: <shape>
    dimension: <length | width | area | angle | count | period | position | outline>   # geometric/structural only
    check_with: {method: "...", measures: "...", source: {key: ..., locator: "..."}}    # unless visible_as_configured
    examples: [<kinds of products>]
    source: {key: <source key>, locator: "<section or statement>"}

Sources file `data_family/sources/<family>.yaml`:
  <key>: {cite: "<full citation>", locator: "<what it covers>", url: "<url opened>", quality: <standard | regulation | manufacturer | peer_reviewed | textbook | secondary>}
