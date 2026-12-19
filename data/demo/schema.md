# Entry and source formats (product card entries)

`entries.yaml` is a YAML list. Each entry:

```yaml
- id: d.<product>.<short_name>          # unique, lower case, prefixed d.
  process: [<process name exactly as in the card's process_route>]
  mode: <defect name, plain words>
  synonyms: [<other names>]
  feature_type: [<part names from the card's features, or part names from ontology.yaml part_type>]
  mechanism: <one sentence: how the process causes it>
  visual_descriptors: <one sentence: what it looks like on this product>
  render_class: local_surface | geometric | structural | none
  detectability: visible_as_configured | other_imaging | not_visual
  shape: line | spot | edge | area | marking | geometric | structural | none     # ontology.yaml shapes
  dimension: length | width | area | angle | count | period | position | outline   # only for geometric / structural
  check_with:                            # only when detectability is other_imaging or not_visual
    method: <the test or imaging that finds it>
    measures: <what it measures>
    source: {key: <source key>, locator: <section or statement>}
  source: {key: <source key>, locator: <section or statement; append "(to be checked)" if not read>}
```

`sources.yaml` is a YAML mapping, one item per source key used:

```yaml
<source key>:
  cite: <authors or organisation, title, publisher or venue, year if known>
  locator: <what the source covers>
  url: <address you actually opened or found>
  quality: standard | regulation | manufacturer | peer_reviewed | textbook | secondary
```
