# Entry format (YAML list). One entry per defect mode.
- id: <short.prefix_name>            # unique, e.g. weld.porosity
  process: [<process names exactly as used in the cards' process_route>]
  mode: <defect mode name>
  synonyms: [<other names used in industry>]
  feature_type: [<part names from the cards' features, or other part names listed in ontology.yaml part_type>]
  mechanism: <how the process causes it, one sentence>
  visual_descriptors: <what it looks like to a camera, plain words, one line>
  render_class: <local_surface | geometric | structural | photometric | marking | not_visual>
  detectability: <visible_as_configured | other_imaging | not_visual>   # with the card's camera set-up
  shape: <line | spot | edge | area | marking | geometric | structural | none>   # see ontology.yaml shapes
  dimension: <length | width | area | angle | count | period | position | outline>   # required for geometric/structural
  check_with: {method: "...", measures: "...", source: {key: <source key>, locator: "..."}}   # required unless visible_as_configured
  source: {key: <source key>, locator: "<section or statement in the source>"}

# Sources file (YAML mapping), one per key used above:
<key>:
  cite: "<full citation>"
  locator: "<what the source covers that you used>"
  url: "<url you actually opened or found in search>"
  quality: <standard | regulation | manufacturer | peer_reviewed | textbook | secondary>
