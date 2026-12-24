# nupyml.signal
<!-- agent-hint
covers: public classes and functions of nupyml.signal, with signatures
source: nupyml/signal/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `KalmanEchoCanceller` | class | `(block_size=256, n_partitions=8, transition=0.998, smoothing=0.5, initial_uncertainty=1.0)` | Echo canceller by the frequency-domain adaptive Kalman filter (Enzner and |
| `MCRANoiseTracker` | class | `(alpha_d=0.95, alpha_s=0.8, alpha_p=0.2, delta=5.0, window=125)` | Noise power by minima controlled recursive averaging (Cohen and Berdugo, |
| `MultidelayEchoCanceller` | class | `(block_size=256, n_partitions=8, mu=0.5, smoothing=0.9, delta=1e-06, double_talk=None, hangover=2)` | Echo canceller by the multidelay block frequency-domain adaptive filter |
| `NLMSEchoCanceller` | class | `(n_taps=512, mu=0.5, delta=1e-06, double_talk=None, hangover=480)` | Echo canceller by the normalised least-mean-squares filter (Nagumo and |
| `OMLSAEnhancer` | class | `(tracker=None, presence_uncertainty=True, alpha=0.92, xi_min_db=-25.0, gain_min_db=-25.0, beta=0.7, local=1, wide=15, zeta_min_db=-10.0, zeta_max_db=-5.0, peak_min_db=0.0, peak_max_db=10.0, q_max=0.95)` | Speech enhancement by the optimally modified log-spectral amplitude |
| `PCEN` | class | `(s=0.025, alpha=0.98, delta=2.0, r=0.5, eps=1e-06)` | Automatic gain control and root compression for each filterbank channel |
| `Resampler` | class | `(up=1, down=3, taps=None)` | ``resample_poly`` for a stream. |
| `SOSFilter` | class | `(sos)` | Second-order sections that filter a stream block by block. |
| `StatisticalVAD` | class | `(threshold=0.2, a01=0.2, a10=0.1, alpha=0.98, xi_min=0.0031622776601683794, noise_smoothing=0.98)` | Speech detector from the likelihood ratio of two Gaussian models, with a |
| `UnbiasedMMSENoiseTracker` | class | `(prior_snr_db=15.0, smoothing=0.8, presence_smoothing=0.9, presence_max=0.99, init_frames=5)` | Noise power in each frequency bin from the unbiased MMSE estimator |
| `butterworth` | function | `(order, cutoff, btype='lowpass', fs=2.0)` | Butterworth filter (Butterworth, 1930, "On the theory of filter |
| `cmvn` | function | `(X, variance=True)` | Cepstral mean (and variance) normalisation over one utterance. |
| `delta` | function | `(X, width=2, order=1)` | Slope of each feature over time (Furui, 1986, "Speaker-independent isolated |
| `detect_endpoints` | function | `(x, sr=16000)` | Find where an isolated utterance starts and ends (Rabiner and Sambur, |
| `dwt` | function | `(x, wavelet='db2', level=None)` | Multilevel DWT. Returns ``[cA_L, cD_L, ..., cD_1]`` (pywt convention). |
| `emd` | function | `(x, max_imfs=8, max_sift=50, tol=0.05)` | Empirical Mode Decomposition into Intrinsic Mode Functions (Huang, 1998). |
| `envelope` | function | `(x)` | Amplitude envelope via the analytic signal (\|Hilbert transform\|). |
| `filtfilt_sos` | function | `(sos, x, padlen=None)` | Zero-phase filtering: run the sections forward, then backward. |
| `find_peaks` | function | `(x, height=None, distance=1)` | Indices of local maxima, optionally above ``height`` and ``distance`` apart. |
| `hyperbolic_location` | function | `(sensors, delays, speed=343.0, covariance=None)` | Position of a source from its delays between sensors. |
| `idwt` | function | `(coeffs, wavelet='db2')` | Invert :func:`dwt`. |
| `istft` | function | `(S, frame_length=256, hop=None, window='hann')` | Invert :func:`stft` by weighted overlap-add (Griffin and Lim, 1984). |
| `kaiser_fir` | function | `(cutoff, width, attenuation=60.0, btype='lowpass', fs=2.0)` | Linear-phase FIR filter by the windowed-sinc method with a Kaiser window |
| `levinson_durbin` | function | `(r, order=None)` | Solve the Toeplitz normal equations of linear prediction in O(order^2) |
| `log_mmse_gain` | function | `(xi, gamma)` | Gain of the log-spectral amplitude estimator (Ephraim and Malah, 1985, |
| `lpc` | function | `(x, order)` | Linear prediction coefficients of one frame by the autocorrelation method |
| `lpc_to_cepstrum` | function | `(a, error=1.0, n_coeffs=13)` | Cepstrum of the all-pole model (Atal, 1974, "Effectiveness of linear |
| `lpc_to_lsf` | function | `(a)` | Line spectral frequencies of a minimum-phase ``A(z)`` (Itakura, 1975, |
| `lsf_to_lpc` | function | `(lsf)` | The polynomial ``A(z)`` of increasing line spectral frequencies, the |
| `mel_spectrogram` | function | `(x, sr=16000, frame_length=256, hop=None, n_filters=26)` | Spectrogram warped onto the mel scale -- frequency as the ear hears it. |
| `mfcc` | function | `(x, sr=16000, frame_length=256, hop=None, n_filters=26, n_coeffs=13)` | Mel-Frequency Cepstral Coefficients -- the classic speech feature. |
| `permutation_entropy` | function | `(x, order=3, delay=1, normalize=False)` | Permutation entropy of a series, in bits (Bandt and Pompe, 2002). |
| `plp` | function | `(x, sr=16000, frame_length=256, hop=None, order=5, n_coeffs=None, rasta=False)` | Perceptual linear prediction cepstra (Hermansky, 1990, "Perceptual linear |
| `preemphasis` | function | `(x, coef=0.97)` | First difference ``y[n] = x[n] - coef x[n-1]``, with ``y[0] = x[0]`` |
| `rasta_filter` | function | `(X, pole=0.98)` | Band-pass each log band over time (Hermansky and Morgan, 1994, "RASTA |
| `real_cepstrum` | function | `(x, n_fft=None, floor=1e-12)` | Inverse transform of the log magnitude spectrum (Bogert, Healy and Tukey, |
| `resample_poly` | function | `(x, up, down, taps=None)` | Change the rate of a 1-D signal by ``up / down`` with a polyphase filter |
| `shifted_delta_cepstra` | function | `(X, d=1, shift=3, blocks=7)` | Stack ``blocks`` differences taken ahead of each frame (Torres-Carrasquillo |
| `sos_filter` | function | `(sos, x, state=None)` | Filter the 1-D signal ``x`` with a cascade of second-order sections. |
| `spectrogram` | function | `(x, frame_length=256, hop=None, window='hann')` | Power spectrogram ``\|STFT\|^2`` -- energy at each time and frequency. |
| `stft` | function | `(x, frame_length=256, hop=None, window='hann')` | Short-time Fourier transform: FFT of each windowed frame. |
| `wavelet_denoise` | function | `(x, wavelet='db2', level=None, threshold=None)` | Denoise by SOFT-THRESHOLDING the detail coefficients. |
| `yin` | function | `(x, sr=16000, fmin=50.0, fmax=500.0, frame_length=None, hop=None, threshold=0.1)` | Pitch of each frame (de Cheveigne and Kawahara, 2002, "YIN, a fundamental |
| `zero_crossing_rate` | function | `(x, frame_length=256, hop=None)` | Fraction of sign changes per frame -- a cheap proxy for pitch/noisiness. |

---
[← nupyml.sequence](sequence.md) · [Home](../index.md) · [nupyml.stats →](stats.md)
