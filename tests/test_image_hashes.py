"""Image hashes against imagehash 5.0.3 and hand-worked images.

The stored hashes come from imagehash on images that already have the size the
hash resizes to, so that its resize filter changes nothing.
"""
import numpy as np
import pytest

from nupyml.image import (
    average_hash, block_mean_hash, difference_hash, hamming_distance,
    perceptual_hash)

STORED = {"average": "c077f66e5007677e",
          "difference": "1558a6a5c25bb5b8",
          "perceptual": "949b3e1a2d9f3702",
          "wavelet": "f3ad7c19b4aea600"}


def _image(height, width, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (height, width)).astype(np.uint8)


def _hex(bits):
    return np.packbits(bits).tobytes().hex()


def test_stored_imagehash_values():
    assert _hex(average_hash(_image(8, 8))) == STORED["average"]
    assert _hex(difference_hash(_image(8, 9))) == STORED["difference"]
    assert _hex(perceptual_hash(_image(32, 32))) == STORED["perceptual"]
    # imagehash.whash with image_scale=64, hash_size=8, Haar
    assert _hex(block_mean_hash(_image(64, 64), 8, 64)) == STORED["wavelet"]


def test_hand_worked_resize():
    image = np.zeros((16, 16), np.uint8)
    image[:, 8:] = 200
    np.testing.assert_array_equal(average_hash(image, 4), [0, 0, 1, 1] * 4)
    np.testing.assert_array_equal(difference_hash(np.tile(np.arange(9) * 20, (8, 1)) / 255), 1)
    # 3 samples into 2 parts: each takes one sample and half of the middle one
    ramp = np.tile([0.0, 0.9, 0.3], (3, 1))       # parts 0.3 and 0.5
    np.testing.assert_array_equal(average_hash(ramp, 2), [False, True, False, True])


@pytest.mark.parametrize("function", [average_hash, difference_hash,
                                      perceptual_hash, block_mean_hash])
def test_stable_under_resize_and_brightness(function):
    y, x = np.mgrid[0:96, 0:128]
    image = 0.4 + 0.3 * np.sin(x / 17) * np.cos(y / 11)
    bits = function(image)
    for other in (image + 0.2, image * 0.7,
                  np.repeat(np.repeat(image, 2, 0), 2, 1),
                  np.stack([image] * 3, axis=-1)):
        assert hamming_distance(bits, function(other)) <= len(bits) // 32
    unrelated = np.random.default_rng(3).random((96, 128))
    assert hamming_distance(bits, function(unrelated)) >= len(bits) // 4


def test_edges():
    assert not average_hash(np.full((10, 13), 77, np.uint8)).any()
    assert not difference_hash(np.ones((1, 1))).any()
    assert perceptual_hash(np.full((5, 5), 0.3)).sum() == 1      # only the mean term
    assert hamming_distance([1, 1, 0], [0, 1, 1]) == 2
    with pytest.raises(ValueError, match="different sizes"):
        hamming_distance([1], [1, 0])
    with pytest.raises(ValueError, match="non-empty"):
        average_hash(np.empty((0, 0)))
    with pytest.raises(ValueError, match="NaN"):
        average_hash(np.array([[np.nan]]))


def test_hamming_distance_refuses_packed_bytes():
    bits = average_hash(_image(8, 8))
    with pytest.raises(ValueError, match="unpack"):
        hamming_distance(np.packbits(bits), np.packbits(~bits))
    assert hamming_distance(bits.astype(int), ~bits) == 64
    with pytest.raises(ValueError, match="uint8 or uint16"):
        average_hash(_image(8, 8).astype(np.int64))


def test_block_mean_hash_reduces_to_256_first():
    # 12 does not divide 256, so the size of the first copy shows in the bits
    def reduce(x, side):
        # exact area average: repeat each sample ``side`` times, then take equal blocks
        for axis in (0, 1):
            x = np.repeat(x, side, axis=axis)
            shape = x.shape[:axis] + (side, -1) + x.shape[axis + 1:]
            x = x.reshape(shape).mean(axis=axis + 1)
        return x

    image = _image(300, 300, 4) / 255
    small = reduce(reduce(image, 256), 12)
    np.testing.assert_array_equal(block_mean_hash(image, 12), (small > np.median(small)).ravel())


def test_perceptual_hash_takes_rounding_noise_as_zero():
    # only the first row of the transform is not zero, and a rising ramp has no
    # positive frequency above zero
    image = np.tile(np.linspace(0, 1, 32), (32, 1))
    for x in (image, image.T):
        np.testing.assert_array_equal(np.flatnonzero(perceptual_hash(x)), [0])
