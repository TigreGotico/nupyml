# Time Series & Forecasting

This page enumerates every public name in nupyml for the subpackages below. Each name is exercised by the project test suite (see the linked test file); the one-liner is a pointer to the class/function docstring.


## `nupyml.timeseries` — tested in `test/test_timeseries.py`

- `KalmanFilter` — The linear-Gaussian Kalman filter and RTS smoother.
- `ExtendedKalmanFilter` — Kalman for nonlinear dynamics, by linearising at each step.
- `UnscentedKalmanFilter` — Kalman for nonlinear dynamics WITHOUT linearising.
- `ParticleFilter` — A filter for when nothing is Gaussian: represent the state by samples.
- `AutoRegressive` — AR(p): regress each value on the previous ``p``.
- `ARMA` — ARMA(p, q): autoregression plus a moving average of the errors.
- `ARIMA` — ARIMA(p, d, q): difference to stationarity, fit ARMA, integrate back.
- `SimpleExponentialSmoothing` — Level only: a geometrically-weighted average of the past.
- `Holt` — Level + trend: forecasts a sloped line.
- `HoltWinters` — Level + trend + season: the full triple exponential smoothing.
- `STL` — Seasonal-Trend decomposition using LOESS.
- `seasonal_decompose` — Classical decomposition into trend, seasonal and remainder.
- `Croston` — Forecasting for INTERMITTENT demand (Croston, 1972).
- `Theta` — The Theta method -- robust extrapolation that won the M3 competition
- `SSA` — Singular Spectrum Analysis: decompose a series by SVD of its trajectory
- `sax` — Symbolic Aggregate approXimation: turn a series into a short STRING
- `dtw_barycenter_averaging` — DBA: the average of a set of series under DYNAMIC TIME WARPING (Petitjean, 2011).
- `fourier_features` — Sine/cosine SEASONAL features for a given period (a Fourier basis).
- `GARCH` — Model the VARIANCE, not the mean: volatility clustering (Bollerslev, 1986).
- `VAR` — Vector autoregression: several series that predict EACH OTHER (Sims, 1980).
- `AutoETS` — Pick the exponential-smoothing model by information criterion (Hyndman, 2002).
- `ProphetForecaster` — A trend that BENDS at changepoints, plus Fourier seasonality (Taylor, 2018).
- `MSTL` — Multiple seasonal-trend decomposition: peel off several cycles (Bandara, 2021).
- `BayesianStructuralTimeSeries` — Forecast by tracking interpretable COMPONENTS with a Kalman filter
- `SARIMA` — Seasonal ARIMA: ARIMA that also models the SEASONAL rhythm (Box & Jenkins).
- `TBATS` — Complex and MULTIPLE seasonality via trig terms + Box-Cox (De Livera, 2011).
- `reconcile_forecasts` — Make hierarchical forecasts COHERENT -- the parts sum to the whole
- `NBeats` — Deep basis-expansion forecasting, no recurrence (Oreshkin et al., 2020).
- `VECM` — Model series that share a long-run EQUILIBRIUM (Engle & Granger, 1987).
- `DynamicFactorModel` — Compress many series into a few COMMON factors (Geweke, 1977).
- `CrostonSBA` — Croston with the Syntetos-Boylan bias correction (Syntetos & Boylan, 2005).
- `CrostonTSB` — Croston that tracks a demand PROBABILITY, not an interval (Teunter, 2011).
- `KalmanEM` — Learn a state-space model's NOISE levels from data (Shumway & Stoffer, 1982).
- `DeepAR` — Forecast a whole predictive DISTRIBUTION, not a mean (Salinas et al., 2020).
- `KShape` — Cluster series by SHAPE, ignoring shift and scale (Paparrizos & Gravano, 2015).
- `convergent_cross_mapping` — Detect nonlinear CAUSALITY from reconstructed attractors (Sugihara, 2012).
- `SPOT` — Flag anomalies by fitting the TAIL, not the whole distribution (Siffer, 2017).
- `BayesianVAR` — VAR that SHRINKS toward a random walk (Litterman's Minnesota prior, 1986).
- `block_bootstrap` — Resample a dependent series WITHOUT destroying its autocorrelation

## `nupyml.tsclass` — tested in `test/test_tsclass.py`

- `Rocket` — Transform each series into ``2 * n_kernels`` random-kernel features.
- `RocketClassifier` — ROCKET features + a ridge classifier -- the canonical ROCKET pipeline.
- `ShapeletTransform` — Turn each series into a vector of distances to sampled shapelets.
- `ShapeletTransformClassifier` — Shapelet-distance features + a random forest.
- `BOSS` — 1-NN over BOSS word histograms, using the (asymmetric) BOSS distance.
- `KNeighborsTimeSeriesClassifier` — k-NN over whole series under an elastic distance (DTW by default).
- `TSFeatureExtractor` — Transform each series (row) into the fixed feature vector above.
- `FEATURE_NAMES` — see `tsclass.FEATURE_NAMES` docstring for parameters and behaviour.
- `matrix_profile` — Return (profile, index): for each window, its nearest-neighbour distance
- `motif` — Index pair (i, j) of the most similar subsequences -- a repeated motif.
- `discord` — Index of the most anomalous subsequence -- the largest profile value.

## `nupyml.signal` — tested in `test/test_signal.py`

- `dwt` — Multilevel DWT. Returns ``[cA_L, cD_L, ..., cD_1]`` (pywt convention).
- `idwt` — Invert :func:`dwt` back to the (approximate) original signal.
- `wavelet_denoise` — Denoise by SOFT-THRESHOLDING the detail coefficients.
- `stft` — Short-time Fourier transform: FFT of each windowed frame.
- `spectrogram` — Power spectrogram ``|STFT|^2`` -- energy at each time and frequency.
- `mel_spectrogram` — Spectrogram warped onto the mel scale -- frequency as the ear hears it.
- `mfcc` — Mel-Frequency Cepstral Coefficients -- the classic speech feature.
- `emd` — Empirical Mode Decomposition into Intrinsic Mode Functions (Huang, 1998).
- `find_peaks` — Indices of local maxima, optionally above ``height`` and ``distance`` apart.
- `envelope` — Amplitude envelope via the analytic signal (|Hilbert transform|).
- `zero_crossing_rate` — Fraction of sign changes per frame -- a cheap proxy for pitch/noisiness.

## `nupyml.sequence` — tested in `test/test_language.py`

- `LinearChainCRF` — A conditional random field over a chain, trained by gradient ascent.
- `StructuredPerceptron` — The CRF's cheap cousin: perceptron updates over whole sequences.
- `dtw_distance` — Dynamic time warping: the cost of the best NONLINEAR alignment.
- `dtw_path` — The warping path itself: which elements of ``a`` map to which of ``b``.
- `levenshtein` — Edit distance: fewest single-character insert/delete/substitute edits.
- `damerau_levenshtein` — Levenshtein plus TRANSPOSITION of two adjacent characters as one edit.
- `hamming` — Positionwise mismatches. Requires equal length -- it does NOT realign.
- `jaro` — Jaro similarity in [0, 1]: designed for short strings like names.
- `jaro_winkler` — Jaro, boosted for strings that share a PREFIX.
- `longest_common_subsequence` — Length of the longest subsequence common to both (not contiguous).
- `needleman_wunsch` — Global sequence alignment -- edit distance's twin from bioinformatics.

_Total public names on this page: 72._
