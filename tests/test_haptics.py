from backend.haptics import (REFERENCE_PATTERNS, TACTONS, alert_pattern, distinctness_report,
                             envelope_similarity, feature_distance, features, score_quiz,
                             validate_pattern)
from backend.labels import CATEGORIES


def test_every_category_has_a_valid_pattern():
    for c in CATEGORIES:
        assert validate_pattern(TACTONS[c].pattern) == [], c


def test_patterns_are_far_apart():
    r = distinctness_report()
    # 1.0 = a factor-of-2 difference on one rhythm feature; we want well over that.
    assert r["min_feature_distance"] > 1.5
    # Timelines should overlap well under half.
    assert r["max_envelope_similarity"] < 0.5


def test_patterns_differ_from_everyday_phone_buzzes():
    for c in CATEGORIES:
        for ref in REFERENCE_PATTERNS.values():
            assert feature_distance(TACTONS[c].pattern, ref) > 1.2
            assert envelope_similarity(TACTONS[c].pattern, ref) < 0.5


def test_pulse_counts_and_evenness_separate_the_set():
    f = {c: features(TACTONS[c].pattern) for c in CATEGORIES}
    assert len({v["pulses"] for v in f.values()}) == 3  # all different counts
    assert f["siren"]["pulse_cv"] > 0.4  # only uneven rhythm
    assert f["horn"]["pulse_cv"] == 0 and f["alarm"]["pulse_cv"] == 0


def test_alarm_follows_temporal_three():
    assert TACTONS["alarm"].pattern == (500, 500, 500, 500, 500)
    assert TACTONS["alarm"].repeat_gap_ms == 1500


def test_alert_pattern_repeats_with_gap():
    p = alert_pattern("alarm", 2)
    assert p == [500, 500, 500, 500, 500, 1500, 500, 500, 500, 500, 500]
    assert len(p) % 2 == 1  # ends on a pulse


def test_identical_patterns_have_zero_distance():
    p = TACTONS["siren"].pattern
    assert feature_distance(p, p) == 0
    assert envelope_similarity(p, p) > 0.99


def test_quiz_scoring():
    trials = [{"played": c, "answered": c, "rt_ms": 1200} for c in CATEGORIES * 4]
    trials[0]["answered"] = "alarm" if trials[0]["played"] != "alarm" else "siren"
    r = score_quiz(trials)
    assert r["trials"] == 12
    assert abs(r["accuracy"] - 11 / 12) < 1e-3
    assert r["meets_target"]
    assert r["most_confused"]["count"] == 1
    assert sum(map(sum, r["confusion"]["matrix"])) == 12


def test_quiz_needs_enough_trials():
    r = score_quiz([{"played": "horn", "answered": "horn"}])
    assert not r["meets_target"]
    assert "at least 9" in r["advice"]
