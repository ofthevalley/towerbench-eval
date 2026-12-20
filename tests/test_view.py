"""The bot's view (no engine): its own seats only, read-only, no battle handle, hidden fields declared."""

import numpy as np
import pytest

from towerbench.view import BotView, PublicRegistry


class Vec:
    vocabulary = ["A", "B"]
    data_version = "16.635.8"
    schema = object()
    metadata = {"config": {"level": 11}, "vocabulary": {"names": ["A", "B"]}}

    def __init__(self):
        self.observations = np.arange(2 * 2 * 3, dtype=np.int32).reshape(2, 2, 3) + 1
        self.masks = np.ones((2, 2, 4), np.uint8)
        self.fields = np.arange(10, dtype=np.int32).reshape(2, 5)

    def card_types(self):
        return {0: "troop"}

    def spell_facts(self, level=None):
        return {1: "fact"}

    def unit_facts(self, level=None):
        return {0: "unit"}

    def fork_from(self, *a):
        raise AssertionError("never reached")


def test_only_own_rows_are_filled():
    v = Vec()
    view = BotView(v)
    view._clear()
    view._fill(v.observations, v.masks, np.array([1]), np.array([0]))
    assert (view.observations[1, 0] == v.observations[1, 0]).all()
    assert not view.observations[1, 1].any() and not view.observations[0].any()
    assert not view.masks[1, 1].any() and view.masks[1, 0].all()


def test_read_only_and_no_battle():
    v = Vec()
    view = BotView(v)
    with pytest.raises(ValueError):
        view.observations[0, 0, 0] = 5
    for name in ("fork_from", "infos", "_env", "seed", "save", "engine"):
        with pytest.raises(AttributeError):
            getattr(view, name)
    assert view.fields is None
    assert view.card_id("B") == 1 and view.card_types() == {0: "troop"} and view.spell_facts() == {1: "fact"}
    assert view.unit_facts(11) == {0: "unit"}
    with pytest.raises(ValueError):
        view.unit_facts(9)
    view.metadata["config"]["level"] = 3  # a copy: the vector's metadata is untouched
    assert v.metadata["config"]["level"] == 11


def test_fields_block_read_only():
    v = Vec()
    view = BotView(v, fields=True)
    with pytest.raises(ValueError):
        view.fields[0, 0] = 1


class F:
    def __init__(self, tag):
        self.tag = tag


class Reg:
    tags = {"own.elixir": "seat", "game.tick": "public", "enemy.hand.true": "hidden", "enemy.ability.state.true": "hidden"}

    def field(self, name):
        return F(self.tags[name])

    def view(self, block, names):
        return {n: block for n in names}


def test_hidden_fields_need_declaring():
    reg = PublicRegistry(Reg(), ["enemy.ability.state.true"])
    assert set(reg.view(None, ["own.elixir", "game.tick", "enemy.ability.state.true"])) == \
        {"own.elixir", "game.tick", "enemy.ability.state.true"}
    assert reg.field("enemy.ability.state.true").tag == "hidden"
    with pytest.raises(PermissionError):
        reg.field("enemy.hand.true")
    with pytest.raises(PermissionError):
        reg.view(None, ["own.elixir", "enemy.hand.true"])
    with pytest.raises(PermissionError):
        reg.views(None)


def test_public_lookahead_enforces_seat_ownership():
    from towerbench.lookahead import PublicLookahead

    class FakeSchema:
        wait = 0
        seat_ints = 4
        info = {"fault": 0}

        @staticmethod
        def play(slot, x, y):
            return 1 + slot * 576 + y * 18 + x

        @staticmethod
        def ability(slot):
            return 1 + 4 * 576 + slot

    class FakeLookaheadVec:
        schema = FakeSchema()

        def __init__(self):
            self.observations = np.arange(2 * 2 * 4, dtype=np.int32).reshape(2, 2, 4)
            self.masks = np.zeros((2, 2, 2307), dtype=np.uint8)
            self.masks[0, 0, 1] = 1
            self.masks[0, 0, 2305] = 1
            self.reseed = None

        def set_lookahead_reseed(self, seed):
            self.reseed = seed

        def lookahead(self, indices, seats, actions, horizon):
            n = len(actions)
            return np.zeros((n, 4), dtype=np.int32), np.zeros((n, 1), dtype=np.int32)

    v = FakeLookaheadVec()
    oracle = PublicLookahead(v, reseed=42)
    oracle._set_allowed([(0, 0)])

    proj = oracle.sweep(0, 0, card_slots=(0,))
    assert proj.actions.tolist() == [1]
    assert not proj.before.flags.writeable
    assert not proj.after20.flags.writeable

    # Caller mask cannot inject illegal actions
    forged_mask = np.ones(2307, dtype=bool)
    proj2 = oracle.sweep(0, 0, card_slots=(0,), mask=forged_mask)
    assert proj2.actions.tolist() == [1]

    # Opponent seat or unowned env must be denied
    with pytest.raises(PermissionError):
        oracle.idle(0, 1)
    with pytest.raises(PermissionError):
        oracle.sweep(1, 0)
    with pytest.raises(PermissionError):
        oracle.ability(0, 1, [0])

    # Clearing allowed seats denies all calls
    oracle._set_allowed(())
    with pytest.raises(PermissionError):
        oracle.idle(0, 0)
