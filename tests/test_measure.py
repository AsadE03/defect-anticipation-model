"""Measurement checks on toy masks (CPU, no models)."""
import numpy as np

from anticipate import measure as M


def rect(h=20, w=100, dy=0, dx=0, size=256):
    m = np.zeros((size, size), bool)
    y0, x0 = 118 + dy, 78 + dx
    m[y0:y0 + h, x0:x0 + w] = True
    return m


def leads(n, size=256, gap=30, length=80):
    m = np.zeros((size, size), bool)
    for i in range(n):
        x = 80 + i * gap
        m[100:100 + length, x:x + 6] = True
    return m


def comb(spacing, size=256):
    m = np.zeros((size, size), bool)
    m[120:130, 40:216] = True
    for x in range(40, 216, spacing):
        m[100:120, x:x + spacing // 2] = True
    return m


def ranges(masks):
    return M.fit_ranges([M.measure(m) for m in masks])


def test_longer_part_is_flagged_on_length():
    good = [rect(w=100 + d, dy=s, dx=-s) for d, s in zip([-2, 0, 1, 2, -1, 0], [0, 2, -3, 1, 4, -2])]
    r = ranges(good)
    assert "length" in M.score(M.measure(rect(w=120)), r)["flagged"]
    assert M.score(M.measure(rect(w=101, dx=5, dy=-4)), r)["flagged"] == []


def test_extra_component_is_flagged_on_count():
    r = ranges([leads(2, gap=30 + d) for d in (-1, 0, 1, 2)])
    assert "components" in M.score(M.measure(leads(3)), r, names=M.names_for("count"))["flagged"]


def test_changed_spacing_is_flagged_on_period():
    r = ranges([comb(16) for _ in range(4)] + [comb(17)])
    s = M.score(M.measure(comb(26)), r, names=M.names_for("period"))
    assert "period" in s["flagged"]


def test_bent_part_is_flagged_on_angle():
    def bar(theta):
        yy, xx = np.mgrid[:256, :256]
        t = np.radians(theta)
        u = (xx - 128) * np.cos(t) + (yy - 128) * np.sin(t)
        v = -(xx - 128) * np.sin(t) + (yy - 128) * np.cos(t)
        return (np.abs(u) < 60) & (np.abs(v) < 5)
    r = ranges([bar(a) for a in (89, 90, 91, 90.5, 89.5)])
    assert "angle" in M.score(M.measure(bar(110)), r, names=M.names_for("angle"))["flagged"]
    assert not M.score(M.measure(bar(90.3)), r, names=M.names_for("angle"))["flagged"]


def test_auroc():
    assert M.auroc([0, 1, 2], [3, 4]) == 1.0
    assert M.auroc([1, 1], [1, 1]) == 0.5


def test_evaluate_per_label():
    train = [{"bar": rect(w=100 + d)} for d in (-2, -1, 0, 1, 2)]
    test_good = [{"bar": rect(w=100 + d, dx=3)} for d in (-1, 0, 1)]
    out = M.evaluate(train, test_good, {"long": [{"bar": rect(w=125)}, {"bar": rect(w=130)}]})
    assert out["long"]["auroc"] == 1.0


def test_evaluate_measured_matches_masks():
    train = [{"bar": rect(w=100 + d)} for d in (-2, -1, 0, 1, 2)]
    good = [{"bar": rect(w=100 + d, dx=3)} for d in (-1, 0, 1)]
    bad = {"long": [{"bar": rect(w=125)}]}
    m = lambda ds: [{p: M.measure(x) for p, x in d.items()} for d in ds]
    stats = {"train_good": m(train), "test_good": m(good), "test_bad": {"long": m(bad["long"])}}
    assert M.evaluate_measured(stats)["long"]["auroc"] == M.evaluate(train, good, bad)["long"]["auroc"] == 1.0


def test_placement_model_learns_toy_positions():
    """Text A means 'top-left', text B 'bottom-right': the model must learn to point by the text."""
    import pytest
    torch = pytest.importorskip("torch")
    from anticipate import pairing as P
    rng = np.random.default_rng(0)
    n, G = 64, P.GRID
    F = rng.normal(size=(n, G, G, 16)).astype(np.float32)
    T = np.zeros((n, 8), np.float32); M = np.zeros((n, G, G), np.float32)
    for i in range(n):
        if i % 2:
            T[i, 0] = 1; M[i, 2:6, 2:6] = 1
        else:
            T[i, 1] = 1; M[i, -6:-2, -6:-2] = 1
    net = P.train(F, M, T, epochs=40, lr=3e-3)
    s = P.scores(P.predict(net, F, T), M)
    assert s["pointing"] > 0.9 and s["lift"] > 5
