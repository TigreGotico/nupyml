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
