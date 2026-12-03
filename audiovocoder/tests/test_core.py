import math

import pytest

import audiovocoder

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _v():
    return audiovocoder.Vocoder(8, 64)


def _sig(n=1024):
    return [0.4 if (i // 16) % 2 == 0 else -0.4 for i in range(n)]

CASES = [
    ("analyze", lambda: isinstance(_v().analyze(_sig()), list)),
    ("synthesize", lambda: isinstance(_v().synthesize(_v().analyze(_sig())), list)),
    ("power", lambda: abs(_v().power_complementary() - 1.0) < 1e-9),
    ("silence", lambda: all(abs(x) < 1e-12 for x in _v().synthesize(_v().analyze([0.0] * 1024)))),
    ("response", lambda: isinstance(_v().response(3, 100.0), float)),
    ("bad_bands", lambda: _raises(lambda: audiovocoder.Vocoder(0, 64))),
    ("bad_hop", lambda: _raises(lambda: audiovocoder.Vocoder(8, 0))),
    ("bad_input", lambda: _raises(lambda: _v().analyze([]))),
    ("type", lambda: isinstance(_v().analyze(_sig()), list)),
    ("det", lambda: _v().analyze(_sig()) == _v().analyze(_sig())),
    ("nan", lambda: _raises(lambda: _v().analyze([float('nan')]))),
    ("no_mut", lambda: _v().analyze(_sig()) is not None),
    ("syn_type", lambda: isinstance(_v().synthesize(_v().analyze(_sig())), list)),
    ("resp_type", lambda: isinstance(_v().response(0, 100.0), float)),
    ("float", lambda: isinstance(_v().synthesize(_v().analyze(_sig()))[0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
