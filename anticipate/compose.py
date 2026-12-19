"""Putting the final top-k list together from ranked entries.

cap_generic   at most `cap` entries from the handling family, and those chosen by how specific they are to the
              product (its handling step on the card, its material, its part types, then narrow before broad); the
              ranker's order decides everything else. Handling applies to every product, so unchecked it fills every
              list with the same generic modes.
layered       the product's own entries first; family entries that say something new (not a near duplicate of an
              entry already chosen) fill only the places the product's own entries leave empty (family_slots=0, the
              default); a product with no entries of its own gets the family list. Rater round 2: reserving 3 places
              for family entries pushed out good own entries (coverage 0.687 -> 0.481 on VisA).
mix           THE DEFAULT. The product's own top k and the family top k together (family entries that repeat an own
              entry dropped); every entry is then named in all its forms. Rater round 2, strict, exact or covered:
              own 0.68 / 0.69, family 0.45 / 0.55, own + family 0.75 / 0.83 (MVTec AD / VisA); precision drops a
              little (0.35 -> 0.29, 0.42 -> 0.39). Own entries give the specific modes, family entries the ones the
              card's author did not think of; both exist for any new product (own entries are written from the card).
Rater round 2 also found the handling limit (cap_generic) removes correct answers (real labels include handling
damage): the family list is the ranker's top k without it; cap_generic is kept for the ablation.
"""
from . import knowledge as K

GENERIC = "handling and packaging"


def handling_priority(e, card, ont, generic_family=GENERIC) -> tuple:
    """Higher = more specific to this product. Uses the entry's own scope, never labels."""
    on_card = bool(set(e.process) & set(card.processes))
    mat = bool(e.materials) and bool(set(e.materials) & ont.card_groups(card))
    part = bool((ont.part_types(e.feature_type) - {"whole"}) & ont.part_types(card.features))
    breadth = len(e.materials or ont.family_materials.get(generic_family, ())) + len(e.process)
    return (on_card, mat, part, -breadth)


def cap_generic(ranked, card, ont, k=10, cap=2, generic_family=GENERIC):
    """ranked: [(entry, part)] in ranker order -> top k with at most `cap` generic-family entries."""
    is_gen = [ont.families(e.process) == {generic_family} for e, _ in ranked]
    gen = sorted((i for i, g in enumerate(is_gen) if g),
                 key=lambda i: (handling_priority(ranked[i][0], card, ont, generic_family), -i), reverse=True)
    keep = set(gen[:cap])
    out = [x for i, x in enumerate(ranked) if not is_gen[i] or i in keep]
    return out[:k]


def layered(own, family, k=10, family_slots=0, embed=None, dup=0.75):
    """own, family: [(entry, part)] ranked. Own entries first, family entries that are not near duplicates fill the
    last `family_slots` places (more if `own` is short)."""
    if not own:
        return family[:k]
    head = own[:k - family_slots]
    if embed is None:
        from .evaluate import embed as embed
    text = lambda e: f"{e.mode}: {e.visual_descriptors}"
    chosen = list(head)
    cand = [x for x in family if x[0].mode not in {e.mode for e, _ in chosen}]
    if cand:
        A = embed([text(e) for e, _ in chosen]) if chosen else None
        B = embed([text(e) for e, _ in cand])
        for j, x in enumerate(cand):
            if len(chosen) >= k:
                break
            if A is None or (A @ B[j]).max() < dup:
                chosen.append(x)
    for x in own[len(head):]:                    # still short: the product's own next entries
        if len(chosen) >= k:
            break
        chosen.append(x)
    return chosen[:k]


def mix(own, family, k=10, k_family=10, embed=None, dup=0.75):
    """own, family: [(entry, part)] ranked -> own[:k] followed by the family's top k_family that are not the same mode
    or a near duplicate (embedding similarity >= dup) of an own entry already chosen."""
    head = list(own[:k])
    cand = [x for x in family[:k_family] if x[0].mode not in {e.mode for e, _ in head}]
    if not head or not cand:
        return head + cand
    if embed is None:
        from .evaluate import embed as embed
    text = lambda e: f"{e.mode}: {e.visual_descriptors}"
    A = embed([text(e) for e, _ in head]); B = embed([text(e) for e, _ in cand])
    return head + [x for j, x in enumerate(cand) if (A @ B[j]).max() < dup]
