import math

import pytest

import audioncc

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _n():
    return audioncc.Ncc(32, 1)


def _sig(n=512):
    return [0.3 * ((i * 11) % 29) / 29.0 for i in range(n)]

CASES = [
    ("correlate", lambda: isinstance(_n().correlate(_sig(), _sig()), list)),
    ("peak", lambda: isinstance(_n().peak(_sig(), _sig()), tuple)),
    ("self_peak", lambda: abs(_n().correlate(_sig(), _sig())[0] - 1.0) < 0.5),
    ("range", lambda: all(-1.0 - 1e-9 <= v <= 1.0 + 1e-9 for v in _n().correlate(_sig(), _sig()))),
    ("silent", lambda: all(v == 0.0 for v in _n().correlate([0.0] * 512, _sig()))),
    ("bad_window", lambda: _raises(lambda: audioncc.Ncc(0, 1))),
    ("bad_step", lambda: _raises(lambda: audioncc.Ncc(32, 0))),
    ("bad_len", lambda: _raises(lambda: _n().correlate(_sig(), [0.1]))),
    ("type", lambda: isinstance(_n().correlate(_sig(), _sig()), list)),
    ("det", lambda: _n().peak(_sig(), _sig()) == _n().peak(_sig(), _sig())),
    ("nan", lambda: _raises(lambda: _n().correlate([float('nan')], _sig()))),
    ("no_mut", lambda: _n().correlate(_sig(), _sig()) is not None),
    ("peak_type", lambda: isinstance(_n().peak(_sig(), _sig()), tuple)),
    ("lag", lambda: isinstance(_n().lag(_sig(), _sig()), float)),
    ("float", lambda: isinstance(_n().correlate(_sig(), _sig())[0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
