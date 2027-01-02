from towerbench import sdk
from towerbench.deck import Deck


def test_registered_variant_matches_without_changing_played_deck(monkeypatch):
    snapshot = sdk.REF._load_bundled_fallback()
    snapshot["snapshot_id"] = "17.456.261213-20261231"
    monkeypatch.setattr(sdk, "auto_detect_crforge", lambda *args: (None, None))
    monkeypatch.setattr(sdk.REF, "resolve_snapshot", lambda **kwargs: sdk.REF.ResolvedSnapshot(snapshot, "bundled"))
    variant = {
        "cards": ["Zap", "AngryBarbarians", "MiniPekka", "Golem", "Phoenix", "Fireball", "Bomber", "DarkWitch"],
        "slots": ["evo", "evo", "hero"] + ["normal"] * 5,
        "tower": "King_PrincessTowers",
    }
    evaluator = sdk.Evaluator(deck=variant, opponents="none", offline=True)
    assert evaluator.matched_pool_slug == "golem"
    assert evaluator.pool["__user_deck__"]["crforge"]["cards"] == variant["cards"]
    assert "Bomber" not in evaluator.pool["golem"]["crforge"]["cards"]
    assert len(evaluator.deck_slugs) == len(snapshot["decks"])
    snapshot["registered_variants"] = {}
    assert sdk.Evaluator(deck=variant, opponents="none").matched_pool_slug is None


def test_snapshot_alias_is_exact_and_unambiguous():
    deck = Deck.from_dict(sdk.REF._load_bundled_fallback()["decks"][0])
    cf = deck.to_pool_entry()["crforge"]
    canonical = {("other",): "home", ("second",): "away"}
    variants = {"home": [cf]}
    snap = {"registered_variants": variants}
    assert sdk._specialist_slug(deck, canonical, snap, None) == "home"
    for change in ({"tower": "other"}, {"forms": ["normal"] * 8}):
        changed = {"registered_variants": {"home": [{**cf, **change}]}}
        assert sdk._specialist_slug(deck, canonical, changed, None) is None
    variants["away"] = [cf]
    assert sdk._specialist_slug(deck, canonical, snap, None) is None
    canonical[deck.canonical_key()] = "canonical"
    assert sdk._specialist_slug(deck, canonical, snap, None) == "canonical"
