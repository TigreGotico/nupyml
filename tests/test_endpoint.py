"""Endpoint detection on synthetic bursts with known limits."""
import numpy as np
import pytest

from nupyml.signal import detect_endpoints

SR = 8000


def background(seconds=1.5, level=0.002):
    # a low hum: few zero crossings, a steady energy
    t = np.arange(int(seconds * SR)) / SR
    return level * np.sin(2 * np.pi * 100 * t + 0.1)


def tone(x, start, end, amplitude, hz):
    t = np.arange(start, end) / SR
    x[start:end] = amplitude * np.sin(2 * np.pi * hz * t + 0.3)


def test_vowel_limits():
    x = background()
    tone(x, 4000, 7200, 0.5, 200)
    assert detect_endpoints(x, SR) == (4000, 7200)


def test_weak_fricatives_move_the_limits_out():
    x = background()
    tone(x, 4000, 7200, 0.5, 200)
    tone(x, 3200, 4000, 0.002, 3000)      # 100 ms with 60 crossings per frame
    tone(x, 7200, 7600, 0.002, 3000)      # 50 ms after
    assert detect_endpoints(x, SR) == (3200, 7600)


def test_two_noisy_frames_are_not_enough():
    x = background()
    tone(x, 4000, 7200, 0.5, 200)
    tone(x, 3840, 4000, 0.002, 3000)
    tone(x, 7200, 7360, 0.002, 3000)
    assert detect_endpoints(x, SR) == (4000, 7200)


def test_a_bump_below_the_upper_threshold_is_not_speech():
    x = background()
    tone(x, 2000, 2800, 0.006, 100)       # three times the floor
    tone(x, 4000, 7200, 0.5, 200)
    assert detect_endpoints(x, SR) == (4000, 7200)


def test_digital_silence_around_a_word():
    x = np.zeros(SR)
    tone(x, 2400, 5600, 0.5, 200)
    assert detect_endpoints(x, SR) == (2400, 5600)


@pytest.mark.parametrize("x", [np.zeros(SR), background()], ids=["zeros", "noise"])
def test_no_speech(x):
    assert detect_endpoints(x, SR) is None


def test_short_signal_is_an_error():
    with pytest.raises(ValueError):
        detect_endpoints(np.zeros(500), SR)


# 80 samples are 10 ms at SR; the floor is the energy of the hum alone
def with_vowel(peak, hz=100):
    x = np.zeros(12000)
    tone(x, 0, 12000, 0.002, hz)
    tone(x, 4000, 7200, peak * 0.002, 200)
    return x


def test_hiss_moves_both_limits_by_25_frames():
    # 60 crossings in each frame: the cap of 25 makes each frame count
    assert detect_endpoints(with_vowel(250, hz=3000), SR) == (4000 - 25 * 80, 7200 + 25 * 80)


def test_lower_threshold_is_at_most_four_times_the_floor():
    x = with_vowel(250)
    tone(x, 3200, 4000, 0.002 * 6, 100)       # 4 < 6 < 0.03 * 249 + 1
    assert detect_endpoints(x, SR) == (3200, 7200)


def test_upper_threshold_is_five_times_the_lower_one():
    x = with_vowel(250)
    tone(x, 2000, 2800, 0.002 * 17, 100)      # 4 < 17 < 20
    assert detect_endpoints(x, SR) == (4000, 7200)


def test_weak_word_uses_three_percent_of_the_peak():
    x = with_vowel(50)                        # 0.03 * 49 + 1 = 2.5 floors
    tone(x, 3200, 4000, 0.002 * 3.2, 100)
    assert detect_endpoints(x, SR) == (3200, 7200)


def test_crossing_threshold_has_two_deviations():
    x = with_vowel(250)
    for start in range(0, 800, 160):          # crossings 2 and 14: 8 + 2 * 6 = 20
        tone(x, start, start + 80, 0.002, 700)
    tone(x, 3200, 4000, 0.002, 800)           # about 16
    assert detect_endpoints(x, SR) == (4000, 7200)


def test_crossing_threshold_has_not_three_deviations():
    x = with_vowel(250)
    for start in range(0, 800, 160):          # crossings 2 and 14: 8 + 2 * 6 = 20
        tone(x, start, start + 80, 0.002, 700)
    tone(x, 3200, 4000, 0.002, 1100)          # about 22, below the cap of 25
    assert detect_endpoints(x, SR) == (3200, 7200)
