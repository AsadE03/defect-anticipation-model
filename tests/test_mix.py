import numpy as np
from types import SimpleNamespace as NS
from anticipate import compose as C


def _e(mode, v):
    return (NS(mode=mode, visual_descriptors=""), None), v


def test_mix_keeps_own_then_new_family():
    vec = {}
    own = []
    for m, v in (("crack", [1, 0, 0]), ("scratch", [0, 1, 0])):
        x, vec[m] = _e(m, v); own.append(x)
    fam = []
    for m, v in (("crack", [1, 0, 0]), ("hairline fracture", [0.99, 0.1, 0]), ("dent", [0, 0, 1])):
        x, vec[m] = _e(m, v); fam.append(x)
    embed = lambda ts: np.array([np.array(vec[t.split(":")[0]]) / np.linalg.norm(vec[t.split(":")[0]]) for t in ts])
    out = [e.mode for e, _ in C.mix(own, fam, embed=embed)]
    assert out == ["crack", "scratch", "dent"]
    assert [e.mode for e, _ in C.mix([], fam, embed=embed)] == ["crack", "hairline fracture", "dent"]
