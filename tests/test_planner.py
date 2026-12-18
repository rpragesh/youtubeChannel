from ramayana.planner.episodes import KANDAS, load_episodes, validate_episodes


def test_episode_list_is_consistent(settings):
    eps = load_episodes(settings.data_dir)
    assert len(eps) >= 80
    assert validate_episodes(eps, settings.config_dir) == []


def test_every_kanda_is_covered_in_order(settings):
    eps = load_episodes(settings.data_dir)
    seen = []
    for e in eps:
        if not seen or seen[-1] != e.kanda:
            seen.append(e.kanda)
    assert tuple(seen) == KANDAS


def test_every_episode_has_hindi_title(settings):
    for e in load_episodes(settings.data_dir):
        assert any("\u0900" <= ch <= "\u097f" for ch in e.title_hi), e.number


def test_uttara_episodes_are_flagged_for_review(settings):
    for e in load_episodes(settings.data_dir):
        if e.kanda == "uttara":
            assert e.review, e.number
