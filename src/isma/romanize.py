"""Latin-script romanization so MMS_FA's character vocab applies.

uroman returns lowercase Latin for all 1100+ languages it covers.
"""

from __future__ import annotations

from functools import lru_cache


@lru_cache(maxsize=1)
def _uroman():
    from uroman import Uroman

    return Uroman()


def romanize(words: list[str]) -> list[str]:
    ur = _uroman()
    return [ur.romanize_string(w).strip().lower() for w in words]
