# nupyml.signal
<!-- agent-hint
covers: public classes and functions of nupyml.signal, with signatures
source: nupyml/signal/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

0 classes and 13 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `dwt` | function | `(x, wavelet='db2', level=None)` | Multilevel DWT. Returns ``[cA_L, cD_L, ..., cD_1]`` (pywt convention). |
| `emd` | function | `(x, max_imfs=8, max_sift=50, tol=0.05)` | Empirical Mode Decomposition into Intrinsic Mode Functions (Huang, 1998). |
| `envelope` | function | `(x)` | Amplitude envelope via the analytic signal (\|Hilbert transform\|). |
| `find_peaks` | function | `(x, height=None, distance=1)` | Indices of local maxima, optionally above ``height`` and ``distance`` apart. |
| `idwt` | function | `(coeffs, wavelet='db2')` | Invert :func:`dwt`. |
| `istft` | function | `(S, frame_length=256, hop=None, window='hann')` | Invert :func:`stft` by weighted overlap-add (Griffin and Lim, 1984). |
| `mel_spectrogram` | function | `(x, sr=16000, frame_length=256, hop=None, n_filters=26)` | Spectrogram warped onto the mel scale -- frequency as the ear hears it. |
| `mfcc` | function | `(x, sr=16000, frame_length=256, hop=None, n_filters=26, n_coeffs=13)` | Mel-Frequency Cepstral Coefficients -- the classic speech feature. |
| `permutation_entropy` | function | `(x, order=3, delay=1, normalize=False)` | Permutation entropy of a series, in bits (Bandt and Pompe, 2002). |
| `spectrogram` | function | `(x, frame_length=256, hop=None, window='hann')` | Power spectrogram ``\|STFT\|^2`` -- energy at each time and frequency. |
| `stft` | function | `(x, frame_length=256, hop=None, window='hann')` | Short-time Fourier transform: FFT of each windowed frame. |
| `wavelet_denoise` | function | `(x, wavelet='db2', level=None, threshold=None)` | Denoise by SOFT-THRESHOLDING the detail coefficients. |
| `zero_crossing_rate` | function | `(x, frame_length=256, hop=None)` | Fraction of sign changes per frame -- a cheap proxy for pitch/noisiness. |

---
[← nupyml.sequence](sequence.md) · [Home](../index.md) · [nupyml.stats →](stats.md)
