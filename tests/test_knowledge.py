"""Checks that run on a laptop without a GPU or model downloads (except the scoring test's sentence encoder)."""
import numpy as np
import pytest

from anticipate import knowledge as K
from anticipate.evaluate import specificity, spatial
from anticipate.rank import build, rank, top_k_modes


@pytest.fixture(scope="module")
def art():
    return K.load_kb(), K.load_cards(), K.load_sources()


def test_artefacts_valid(art):
    assert K.validate(*art, K.load_ontology()) == []


def test_soft_retrieval_finds_a_renamed_process(art):
    """A new product whose process is named differently but sits in a known family inherits that family's modes."""
    kb, cards, _ = art
    ont = K.load_ontology()
    ont.family["cold forging of bolts"] = "metal forming"          # an unseen name for a known family
    card = cards["screw"]
    new = K.Card(**{**card.__dict__, "key": "bolt", "process_route": [
        {"op": "bolt heads forged", "process": "cold forging of bolts"}]})
    assert not K.retrieve(new, kb)                                 # exact matching finds nothing
    got = {e.id for e, _ in K.retrieve_soft(new, kb, ont)}
    assert {"fast.forging_crack", "fast.thread_lap", "stamp.burr"} <= got
    assert not any(i.startswith(("glass.", "haz.", "tab.")) for i in got)


def test_soft_retrieval_keeps_every_exact_match(art):
    kb, cards, _ = art
    ont = K.load_ontology()
    for c in cards.values():
        soft = {e.id for e, _ in K.retrieve_soft(c, kb, ont)}
        assert {e.id for e in K.retrieve(c, kb)} <= soft


def test_pairing_falls_back_to_part_type(art):
    kb, cards, _ = art
    ont = K.load_ontology()
    e = next(x for x in kb if x.id == "stamp.burr")                # feature types: edge, prong, hole edge
    card = K.Card(**{**cards["pill"].__dict__, "features": ["tablet edge", "tablet face"]})
    assert K.pair(e, card, ont) == ["tablet edge"]


def test_hidden_modes_have_a_check(art):
    kb, _, src = art
    for e in kb:
        if e.detectability != "visible_as_configured":
            assert e.check_with and e.check_with["source"]["key"] in src


def test_every_entry_cites_a_source(art):
    kb, _, src = art
    for e in kb:
        assert e.source["key"] in src and src[e.source["key"]]["quality"]


def test_cards_have_no_defect_words(art):
    _, cards, _ = art
    for c in cards.values():
        assert K.card_leaks(c) == [], c.key


def test_retrieval_stays_within_the_product(art):
    kb, cards, _ = art
    ids = [e.id for e in K.retrieve(cards["screw"], kb)]
    assert "fast.thread_lap" in ids and not any(i.startswith(("glass.", "tab.", "zip.")) for i in ids)


def test_pairing_attaches_parts(art):
    kb, cards, _ = art
    lap = next(e for e in kb if e.id == "fast.thread_lap")
    assert K.pair(lap, cards["screw"]) == ["thread"]


def test_ranking_is_bounded_and_distinct(art):
    kb, cards, src = art
    top = top_k_modes(rank(build(cards["bottle"], K.retrieve(cards["bottle"], kb), K.pair, src)), 10)
    assert len(top) == 10 and len({h.entry_id for h in top}) == 10


def test_specificity_and_spatial():
    assert specificity("deformation") == 0.5 and specificity("thread lap") == 1.0
    s = spatial([{"inside": 50, "defect": 100, "part": 100, "image": 1000}])
    assert s["sp"] == 0.5 and s["lift"] == 5.0
    assert np.isclose(spatial([{"inside": 10, "defect": 10, "part": 1000, "image": 1000}])["lift"], 1.0)


def test_layout_mask_splits_an_elongated_object():
    from anticipate.regions import PartFinder
    obj = np.zeros((100, 100), bool); obj[45:55, 10:90] = True; obj[40:60, 10:20] = True   # wide end on the left
    head = PartFinder.layout_mask(obj, [0.0, 0.15]); tip = PartFinder.layout_mask(obj, [0.85, 1.0])
    assert head[:, :25].sum() > 0 and head[:, 50:].sum() == 0 and tip[:, 75:].sum() > 0


def test_part_marks_follow_the_object():
    import numpy as np
    from anticipate.regions import PartFinder
    m = K.load_marks("capsule")
    assert m and {"capsule cap", "capsule body", "printed text"} <= set(m["parts"])
    obj = np.zeros((200, 400), bool); obj[50:150, 40:360] = True          # a capsule placed elsewhere, other size
    cap = PartFinder.marks_mask(m, "capsule cap", obj); body = PartFinder.marks_mask(m, "capsule body", obj)
    assert cap.any() and body.any() and not (cap & body).any()
    assert np.nonzero(cap)[1].mean() < np.nonzero(body)[1].mean()        # cap on the left, as marked
    assert not (cap & ~obj).any()


def test_part_marks_registration():
    import numpy as np
    from PIL import Image
    from anticipate.regions import PartFinder
    rng = np.random.default_rng(0)
    ref = np.zeros((448, 448, 3), np.uint8); ref[150:300, 150:300] = 200
    m = dict(K.load_marks("cable"), _ref=ref)
    moved = np.roll(ref, (12, -8), axis=(0, 1)) + rng.integers(0, 20, ref.shape).astype(np.uint8)
    full = np.ones((448, 448), bool)
    a = PartFinder.marks_mask(m, "conductor", full, Image.fromarray(ref))
    b = PartFinder.marks_mask(m, "conductor", full, Image.fromarray(moved))
    shift = np.array(np.nonzero(b)).mean(1) - np.array(np.nonzero(a)).mean(1)
    assert abs(shift[0] - 12) <= 2 and abs(shift[1] + 8) <= 2


def _toy_capsule(angle):
    """A dark left half and a light right half, as a marked capsule photo, rotated by angle."""
    import numpy as np
    from PIL import Image
    from scipy import ndimage
    a = np.full((448, 448, 3), 225, np.uint8)
    yy, xx = np.mgrid[:448, :448]
    inside = ((xx >= 92) & (xx <= 352) & (yy >= 160) & (yy <= 283)) | ((xx - 92) ** 2 + (yy - 221) ** 2 <= 61 ** 2) \
        | ((xx - 351) ** 2 + (yy - 221) ** 2 <= 61 ** 2)
    a[inside & (xx < 230)] = 30; a[inside & (xx >= 230)] = (200, 110, 70)
    ref = a.copy()
    im = Image.fromarray(a).rotate(angle, resample=Image.NEAREST, fillcolor=(225, 225, 225))
    obj = ndimage.binary_fill_holes(np.asarray(im).astype(int).sum(-1) < 600)
    return ref, im, obj


def test_part_marks_follow_rotation():
    import numpy as np
    from anticipate.regions import PartFinder
    for angle in (0, 40, 100, 190):
        ref, im, obj = _toy_capsule(angle)
        m = dict(K.load_marks("capsule"), _ref=ref)
        cap = PartFinder.marks_mask(m, "capsule cap", obj, im)
        dark = np.asarray(im).mean(-1) < 80
        assert dark[cap].mean() > 0.9, angle


def test_part_marks_pick_the_closest_view():
    import numpy as np
    from PIL import Image
    from anticipate.regions import _pick_view
    a = np.zeros((448, 448, 3), np.uint8); a[100:200, :] = 255
    b = np.zeros((448, 448, 3), np.uint8); b[:, 100:200] = 255
    marks = {"views": [{"name": "top", "_ref": a}, {"name": "side", "_ref": b}]}
    assert _pick_view(marks, Image.fromarray(b))["name"] == "side"
    assert _pick_view(marks, Image.fromarray(a))["name"] == "top"


def test_routing_lanes(art):
    from anticipate import route
    kb, cards, _ = art
    by = {e.id: e for e in kb}
    screw = cards["screw"]
    assert route.lane(by["fast.thread_lap"], screw) == "render"
    assert route.lane(by["fast.misorientation"], screw) == "measure"
    assert route.lane(by["fast.seam"], screw) == "other imaging"
    assert route.lane(by["fast.decarburisation"], screw) == "other test"
    # a station with a side light sees the sink mark its check names
    lit = K.Card(**{**cards["toothbrush"].__dict__, "imaging_tags": ["top view", "side view"]})
    assert route.lane(by["mould.sink"], cards["toothbrush"]) == "other imaging"
    assert route.lane(by["mould.sink"], lit) == "render"
    p = route.plan(screw, K.retrieve(screw, kb))
    assert sum(p["counts"].values()) == len(K.retrieve(screw, kb))
    assert all(r["method"] for r in p["lanes"]["other test"])
