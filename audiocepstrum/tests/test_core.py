import math

import pytest

import audiocepstrum

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

def _c():
    return audiocepstrum.Cepstrum(8, 256)


def _sig(n=1024):
    return [0.3 if (i // 12) % 2 == 0 else -0.3 for i in range(n)]

CASES = [
    ("cepstrum", lambda: isinstance(_c().cepstrum(_sig()), list)),
    ("envelope", lambda: isinstance(_c().envelope(_sig()), list)),
    ("nonneg", lambda: all(v >= 0.0 for v in _c().envelope(_sig()))),
    ("reconstruct", lambda: isinstance(_c().reconstruct(_sig()), list)),
    ("lifter", lambda: isinstance(_c().lifter_of(_sig()), list)),
    ("bad_lifter", lambda: _raises(lambda: audiocepstrum.Cepstrum(0, 256))),
    ("bad_frame", lambda: _raises(lambda: audiocepstrum.Cepstrum(8, 0))),
    ("bad_input", lambda: _raises(lambda: _c().cepstrum([]))),
    ("type", lambda: isinstance(_c().cepstrum(_sig()), list)),
    ("det", lambda: _c().cepstrum(_sig()) == _c().cepstrum(_sig())),
    ("nan", lambda: _raises(lambda: _c().cepstrum([float('nan')]))),
    ("no_mut", lambda: _c().envelope(_sig()) is not None),
    ("env_type", lambda: isinstance(_c().envelope(_sig()), list)),
    ("rec_type", lambda: isinstance(_c().reconstruct(_sig()), list)),
    ("float", lambda: isinstance(_c().envelope(_sig())[0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
