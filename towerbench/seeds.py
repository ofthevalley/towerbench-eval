"""Commit-reveal seeds.

Before a run the operator draws a secret salt from the operating system's random source and
publishes its SHA-256 (the commitment) together with a drand round that has not been produced yet.
Once the round is out, every game seed and deck draw is derived from the salt, the round's
randomness and the matchup id. After the run the salt is revealed, so anyone can check the
commitment and re-derive the whole schedule; nobody (the operator included) could steer the draws,
because the drand value was unknown when the salt was committed.

Derivation (all strings UTF-8, HMAC-SHA256 keyed with the raw salt bytes):

    seed(matchup)      = int32 from HMAC(salt, "towerbench/v1/seed/{run}/{drand}/{matchup}")
    deck(matchup, bot) = uniform in [0, pool size) from HMAC(salt, "towerbench/v1/deck/{run}/{drand}/{matchup}/{bot}")
    usage deck draw    = u uniform in [0, sum of weights) from HMAC(salt, "towerbench/v2/deck/{run}/{drand}/{matchup}/{bot}"),
                         then the first deck i with weights[0] + ... + weights[i] > u

``drand`` is the round's randomness in hex ("none" when a run was made without a drand round).
The uniform draw takes the first 8 bytes of the digest as an unsigned integer and rejects values in
the incomplete top block (next counter appended to the message), so it is exactly uniform.

Deck draws come in two versions; the run's manifest says which one it used. v1 draws every pool
deck equally often (runs 1-4). v2 draws each deck in proportion to its integer weight, how often it
was played in the replay set (``pool/deck_weights.json``), so the ladder's most played decks come
up most often. With integer weights, the v2 draw is exact too.
"""

from __future__ import annotations

import bisect
import hashlib
import hmac
import itertools
import json
import secrets
import time
import urllib.request

DRAND_URL = "https://api.drand.sh"
"""The League of Entropy's public HTTP endpoint; the default (mainnet, 30 s) chain."""


def new_salt() -> bytes:
    """32 bytes from the OS CSPRNG."""
    return secrets.token_bytes(32)


def commitment(salt: bytes) -> str:
    return hashlib.sha256(salt).hexdigest()


def _digest(salt: bytes, message: str) -> bytes:
    return hmac.new(salt, message.encode("utf-8"), hashlib.sha256).digest()


def game_seed(salt: bytes, run: str, drand: str, matchup: str) -> int:
    """A signed 32-bit battle seed (crforge takes Java ints)."""
    d = _digest(salt, f"towerbench/v1/seed/{run}/{drand}/{matchup}")
    return int.from_bytes(d[:4], "big", signed=True)


def uniform(salt: bytes, message: str, n: int) -> int:
    """An exactly uniform integer in [0, n) from the HMAC stream of ``message``."""
    limit = (2**64 // n) * n
    counter = 0
    while True:
        d = _digest(salt, message if counter == 0 else f"{message}/{counter}")
        x = int.from_bytes(d[:8], "big")
        if x < limit:
            return x % n
        counter += 1


def deck_index(salt: bytes, run: str, drand: str, matchup: str, bot: str, pool_size: int) -> int:
    """v1: every deck equally likely."""
    return uniform(salt, f"towerbench/v1/deck/{run}/{drand}/{matchup}/{bot}", pool_size)


def deck_index_weighted(salt: bytes, run: str, drand: str, matchup: str, bot: str,
                        weights: list[int]) -> int:
    """v2: deck i with probability weights[i] / sum(weights). Weights are positive integers."""
    if not weights or any(not isinstance(w, int) or w <= 0 for w in weights):
        raise ValueError("deck weights must be positive integers")
    cumulative = list(itertools.accumulate(weights))
    u = uniform(salt, f"towerbench/v2/deck/{run}/{drand}/{matchup}/{bot}", cumulative[-1])
    return bisect.bisect_right(cumulative, u)


# -- drand ------------------------------------------------------------------------------------


def _get(url: str, timeout: float = 20.0) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "towerbench-eval"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def drand_info() -> dict:
    return _get(f"{DRAND_URL}/info")


def drand_round_at(info: dict, unix_time: float) -> int:
    """The round produced at ``unix_time`` (rounds start at 1 at the genesis time)."""
    return int((unix_time - info["genesis_time"]) // info["period"]) + 1


def drand_future_round(lead_seconds: int = 120) -> tuple[int, dict]:
    """A round that will be produced about ``lead_seconds`` from now, and the chain info."""
    info = drand_info()
    return drand_round_at(info, time.time() + lead_seconds), info


def drand_fetch(round_: int, wait: bool = True) -> dict:
    """The beacon of ``round_``; waits until it is produced when ``wait``. Checks that the
    randomness is the SHA-256 of the signature (the BLS signature itself is not verified here;
    anyone can verify it against the chain's public key with a drand client)."""
    while True:
        try:
            beacon = _get(f"{DRAND_URL}/public/{round_}")
            break
        except Exception:
            if not wait:
                raise
            time.sleep(10)
    sig = bytes.fromhex(beacon["signature"])
    if hashlib.sha256(sig).hexdigest() != beacon["randomness"]:
        raise ValueError("drand beacon: randomness is not sha256(signature)")
    return beacon
