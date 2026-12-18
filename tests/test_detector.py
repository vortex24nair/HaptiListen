from backend.detector import Detector, DetectorSettings
from backend.haptics import TACTONS


def probs(**kw):
    p = {"horn": 0.0, "siren": 0.0, "alarm": 0.0, "background": 1.0}
    p.update(kw)
    return p


def run(det, seq, start=0.0, step=0.5, level=-30.0):
    out = []
    for i, p in enumerate(seq):
        a = det.update(p, start + i * step, level)
        if a:
            out.append(a)
    return out


def test_needs_two_of_three_windows():
    det = Detector(mode="trained")
    assert run(det, [probs(siren=0.8)]) == []
    det = Detector(mode="trained")
    alerts = run(det, [probs(siren=0.8), probs(siren=0.8)])
    assert len(alerts) == 1 and alerts[0].category == "siren"
    assert alerts[0].pattern == list(TACTONS["siren"].pattern)


def test_single_confident_horn_is_enough():
    det = Detector(mode="trained")
    alerts = run(det, [probs(horn=0.95)])
    assert [a.category for a in alerts] == ["horn"]


def test_ongoing_sound_reminds_only_every_repeat_interval():
    det = Detector(DetectorSettings(repeat_s=8), mode="trained")
    alerts = run(det, [probs(alarm=0.9)] * 40)  # 20 s of alarm
    times = [a.t for a in alerts]
    assert len(alerts) == 3
    assert all(b - a >= 8 for a, b in zip(times, times[1:]))
    assert alerts[1].repeat and not alerts[0].repeat


def test_disabled_category_never_alerts():
    det = Detector(DetectorSettings(enabled={"horn", "alarm"}), mode="trained")
    assert run(det, [probs(siren=0.9)] * 10) == []


def test_silence_is_ignored():
    det = Detector(mode="trained")
    assert run(det, [probs(siren=0.9)] * 5, level=-80) == []


def test_sensitivity_moves_threshold():
    low = Detector(DetectorSettings(sensitivity=0.0), mode="trained")
    high = Detector(DetectorSettings(sensitivity=1.0), mode="trained")
    assert high.threshold("siren") < low.threshold("siren")
    assert run(low, [probs(siren=0.45)] * 4) == []
    assert len(run(high, [probs(siren=0.45)] * 4)) == 1


def test_loud_sound_repeats_pattern_and_trend():
    det = Detector(mode="trained")
    levels = [-50, -48, -40, -30, -18, -15]
    alerts = [det.update(probs(siren=0.9), i * 0.5, lv) for i, lv in enumerate(levels)]
    first = next(a for a in alerts if a)
    assert first.dbfs < -20
    det2 = Detector(mode="trained")
    for i, lv in enumerate(levels[:4]):
        det2.update(probs(), i * 0.5, lv)
    loud = [det2.update(probs(siren=0.9), 2 + i * 0.5, -15) for i in range(2)]
    a = next(x for x in loud if x)
    assert len(a.pattern) == 2 * len(TACTONS["siren"].pattern) + 1
    assert a.trend == "louder"


def test_calibrated_thresholds_override_base():
    det = Detector(mode="trained", calibrated={"siren": 0.8})
    assert abs(det.threshold("siren") - 0.8) < 1e-9
