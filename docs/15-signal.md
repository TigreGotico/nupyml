# Signal processing
<!-- agent-hint
covers: nupyml.signal borders, windows, the inverse STFT, mel bands, peaks, permutation entropy, and DTW on frames
source: nupyml/signal/, nupyml/sequence/distance.py, nupyml/nn/soft_dtw.py
generated: no
verify: PYTHONPATH=. python -m pytest tests/test_docs.py tests/test_signal_repairs.py -q
see: api/signal.md, api/sequence.md
-->

This page gives the rules of `nupyml.signal` at the ends of a signal, and the input shapes of the DTW functions.

## Example

```python
import numpy as np
from nupyml.signal import dwt, idwt, stft, istft, find_peaks
from nupyml.sequence import dtw_distance

x = np.random.RandomState(0).randn(1001)
coeffs = dwt(x, "db2")
y = idwt(coeffs, "db2")
print(len(y), np.allclose(y[:len(x)], x))

padded = np.pad(x, 256)
S = stft(padded, frame_length=256, window=("kaiser", 8.6))
z = istft(S, frame_length=256, window=("kaiser", 8.6))
print(np.allclose(z[256:256 + len(x)], x))

print(find_peaks([0, 2, 2, 2, 0]).tolist())

a = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]])
b = np.array([[0.0, 0.0], [1.0, 1.0], [1.0, 1.0], [2.0, 3.0]])
print(dtw_distance(a, b))
# 1002 True
# True
# [2]
# 3.0
```

## Wavelets

`dwt` uses the Haar or the db2 filter pair. The signal is periodic. A level of odd length first repeats its last sample, so a level of `n` samples gives `ceil(n/2)` coefficients of each kind. PyWavelets `mode="periodization"` has the same lengths. The db2 coefficients of the two libraries are not equal, because the filters start at different samples.

`idwt` gives a signal of even length back exactly. It gives a signal of odd length `n` back as `n + 1` samples: use the first `n`. `wavelet_denoise` returns `n` samples.

## STFT and its inverse

`stft` takes a window by name (`"hann"`, `"hamming"`, `"blackman"`, `"boxcar"`, `"rectangular"`), as `("kaiser", beta)`, as `None` (no taper) or as an array of `frame_length` values. Named windows are periodic. Other names raise `ValueError`. So does a signal shorter than one frame.

`stft` adds no padding. It does not use the samples after the last full frame.

`istft` is the weighted overlap-add of D. W. Griffin and J. S. Lim, "Signal estimation from modified short-time Fourier transform", IEEE Transactions on Acoustics, Speech, and Signal Processing 32(2), 236-243, 1984, [doi:10.1109/TASSP.1984.1164317](https://doi.org/10.1109/TASSP.1984.1164317). For a changed spectrogram, it gives the signal whose STFT is nearest in the squared error.

A sample comes back where the sum of the squared windows over it is not zero. Where the sum is below 1e-10 of its maximum, `istft` gives 0. The first sample under a Hann window is such a place. To get every sample back, pad the signal with `frame_length` zeros at each end, as in the example.

## Mel bands

`mel_spectrogram` rounds the band edges down to FFT bins. A narrow band can then contain no bin. Such a band takes its triangle at the exact bin frequencies, which is the rule of HTK and librosa.

A band that is narrower than the bin spacing contains no bin with either rule. The function gives a `UserWarning` for it. To remove the warning, use a longer `frame_length` or fewer `n_filters`.

## Peaks

`find_peaks` accepts a flat top: a run of equal samples with a lower neighbour on each side. It gives the middle index, and the lower one of two middle indices. A run at an end of the signal is not a peak. With `distance`, two kept peaks are at least `distance` samples apart, and the result is that of `scipy.signal.find_peaks`.

## Permutation entropy

`permutation_entropy` measures how irregular a series is. It looks at each window of `order` values and records only the order of those values. The result is the Shannon entropy of these order patterns, in bits. A series that only rises has one pattern and gives 0. White noise gives a value near `log2(order!)`. With `normalize=True` the result is from 0 to 1.

The measure is from C. Bandt and B. Pompe, "Permutation entropy: a natural complexity measure for time series", Physical Review Letters 88, 174102, 2002, [doi:10.1103/PhysRevLett.88.174102](https://doi.org/10.1103/PhysRevLett.88.174102). The example below is the worked example of that paper.

```python
from nupyml.signal import permutation_entropy

x = [4, 7, 9, 10, 6, 11, 3]
print(round(permutation_entropy(x, order=2), 3))
print(round(permutation_entropy(x, order=3), 3))
print(round(permutation_entropy(x, order=3, normalize=True), 3))
# 0.918
# 1.522
# 0.589
```

Of two equal values, the earlier one counts as the smaller. A series with many equal values, such as a coarsely quantised recording, therefore looks more regular than it is. A count of patterns is poor unless the series is much longer than `order!`.

## DTW on frames

`dtw_distance`, `dtw_path`, `soft_dtw` and `dtw_barycenter_averaging` accept `(time,)` and `(time, features)` arrays, such as MFCC frames. `dtw_distance` and `dtw_path` use the Euclidean norm of the difference of two frames. `soft_dtw` uses the squared Euclidean distance. `KNeighborsTimeSeriesClassifier` accepts `(n_series, time, features)`.

The `window` of `dtw_distance` must be at least the difference of the two lengths. A smaller one raises `ValueError`, because no warping path fits.

---
[← Export to torch and loom](14-export-torch-loom.md) · [Home](index.md)
