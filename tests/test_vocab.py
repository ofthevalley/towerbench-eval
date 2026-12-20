"""Vocabulary translation (no engine): a fake schema and vector stand in for crforge's."""

import numpy as np
import pytest

from towerbench import vocab as V
from towerbench.bots import Bot


class FakeSchema:
    header = {"tick": [0], "hand_card": [1, 2], "next_card": [3], "entity_count": [4]}
    header_ints = 5
    entity = {"kind": 0, "row": 1}
    entity_ints = 2
    max_entities = 3


class FakeVector:
    def __init__(self, names, obs):
        self.vocabulary = names
        self.data_version = "env-v"
        self.schema = FakeSchema()
        self.observations = obs
        self.masks = np.ones((1, 2, 4), bool)


class Recorder(Bot):
    max_batch = 1

    def bind(self, vector, registry=None):
        self.vector = vector

    def act(self, envs, seats):
        self.seen = np.array(self.vector.observations[envs[0], seats[0]])
        self.row_errors = [(0, 0, "x")]
        return np.zeros(len(envs), np.int32)

    def game_stats(self, env, seat):
        return {"n": 1}

    def describe(self):
        return {"name": "rec"}


@pytest.fixture
def remapped(monkeypatch):
    env_names = ["A", "B", "C", "Gone"]            # the battle's numbering
    bot_names = ["A", "Aa", "B", "Bb", "C", "New"]  # the bot's: names added, one removed
    voc = {"data_version": "bot-v", "names": bot_names, "names_sha256": V.names_sha256(bot_names)}
    monkeypatch.setattr(V, "load_vocabulary", lambda version: voc)
    # tick, hand [B, -1], next C, 2 entities: (kind 7, row Gone), (kind 7, row A), unused slot (9, 1)
    obs = np.zeros((1, 2, 11), np.int32)
    obs[0, 0] = [123, 1, -1, 2, 2, 7, 3, 7, 0, 9, 1]
    vec = FakeVector(env_names, obs)
    bot = V.VocabRemap(Recorder(), "bot-v")
    bot.bind(vec)
    return bot, vec, obs


def test_ids_follow_the_names(remapped):
    bot, vec, obs = remapped
    bot.act(np.array([0]), np.array([0]))
    seen = bot.inner.seen
    assert seen[0] == 123                 # tick: not an id, untouched
    assert seen[1] == 2 and seen[2] == -1  # hand: B (1 -> 2), none stays -1
    assert seen[3] == 4                   # next card: C (2 -> 4)
    assert seen[4] == 2 and seen[5] == 7  # entity count and kind untouched
    assert seen[6] == 6                   # "Gone" is not in the bot's list: one past its last id
    assert seen[8] == 0                   # A keeps id 0
    assert seen[10] == 2                  # an unused slot's row is translated too (never read)
    assert vec.observations[0, 0, 1] == 1  # the battle's own observation is left alone


def test_wrapper_passes_through(remapped):
    bot, vec, _ = remapped
    assert bot.max_batch == 1
    assert bot.inner.vector.vocabulary == ["A", "Aa", "B", "Bb", "C", "New"]
    assert bot.inner.vector.masks is vec.masks
    bot.act(np.array([0]), np.array([0]))
    assert bot.row_errors == [(0, 0, "x")]
    assert bot.game_stats(0, 0) == {"n": 1}
    d = bot.describe()
    assert d["name"] == "rec" and d["vocabulary_remap"]["to"] == "bot-v"
    assert d["vocabulary_remap"]["names_missing_in_target"] == 1


def test_fresh_observations_each_call(remapped):
    bot, vec, obs = remapped
    obs[0, 0, 1] = 0  # the battle moves on: hand slot 0 now holds A
    bot.act(np.array([0]), np.array([0]))
    assert bot.inner.seen[1] == 0
    assert not bot.inner.vector.observations.flags.writeable
    assert bot.inner.vector.card_id("B") == 2  # target vocab id, not source vocab id (1)


def test_shipped_vocabularies_load():
    for version in ("16.635.8", "17.456.261206", "17.456.261209"):
        voc = V.load_vocabulary(version)
        assert voc["names"] == sorted(voc["names"])
    lut, missing = V.translation(V.load_vocabulary("16.635.8")["names"],
                                 V.load_vocabulary("17.456.261209")["names"])
    assert len(missing) == 45 and len(lut) == 1466


def test_field_bots_refused():
    class FieldBot(Bot):
        needs_fields = True
    with pytest.raises(ValueError):
        V.VocabRemap(FieldBot(), "17.456.261209")
