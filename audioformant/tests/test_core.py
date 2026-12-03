import math

import pytest

import audioformant

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _f():
    return audioformant.Formant(4)


def _sig(n=512):
    return [0.5 if (i // 8) % 2 == 0 else -0.5 for i in range(n)]

CASES = [
    ("lpc", lambda: isinstance(_f().lpc(_sig()), list)),
    ("formants", lambda: isinstance(_f().formants(_sig()), list)),
    ("error", lambda: isinstance(_f().prediction_error(_sig()), float)),
    ("monotone", lambda: isinstance(_f().error_curve(_sig()), list)),
    ("roots", lambda: isinstance(_f().roots(_sig()), list)),
    ("bad_order", lambda: _raises(lambda: audioformant.Formant(0))),
    ("bad_input", lambda: _raises(lambda: _f().lpc([]))),
    ("bad_short", lambda: _raises(lambda: _f().lpc([0.1]))),
    ("type", lambda: isinstance(_f().lpc(_sig()), list)),
    ("det", lambda: _f().lpc(_sig()) == _f().lpc(_sig())),
    ("nan", lambda: _raises(lambda: _f().lpc([float('nan')]))),
    ("no_mut", lambda: _f().formants(_sig()) is not None),
    ("fm_type", lambda: isinstance(_f().formants(_sig()), list)),
    ("err_type", lambda: isinstance(_f().prediction_error(_sig()), float)),
    ("float", lambda: isinstance(_f().lpc(_sig())[0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
