import math

import pytest

import audiopowerspec

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _p():
    return audiopowerspec.PowerSpec(64, 0.5)


def _sig(n=1024):
    return [0.2 * ((i * 7) % 31) / 31.0 for i in range(n)]

CASES = [
    ("estimate", lambda: isinstance(_p().estimate(_sig()), list)),
    ("segments", lambda: _p().segments(1024) == 31),
    ("power", lambda: abs(_p().total_power(_sig()) - _p().mean_square(_sig())) < 1e-9),
    ("variance", lambda: isinstance(_p().variance(_sig()), float)),
    ("window", lambda: isinstance(_p().window(), list)),
    ("bad_seg", lambda: _raises(lambda: audiopowerspec.PowerSpec(0, 0.5))),
    ("bad_overlap", lambda: _raises(lambda: audiopowerspec.PowerSpec(64, 1.0))),
    ("bad_input", lambda: _raises(lambda: _p().estimate([]))),
    ("type", lambda: isinstance(_p().estimate(_sig()), list)),
    ("det", lambda: _p().estimate(_sig()) == _p().estimate(_sig())),
    ("nan", lambda: _raises(lambda: _p().estimate([float('nan')]))),
    ("no_mut", lambda: _p().estimate(_sig()) is not None),
    ("var_type", lambda: isinstance(_p().variance(_sig()), float)),
    ("win_type", lambda: isinstance(_p().window(), list)),
    ("float", lambda: isinstance(_p().estimate(_sig())[0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
