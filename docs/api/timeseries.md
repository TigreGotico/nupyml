# nupyml.timeseries
<!-- agent-hint
covers: public classes and functions of nupyml.timeseries, with signatures
source: nupyml/timeseries/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

32 classes and 8 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `ARIMA` | class | `(p=1, d=1, q=0)` | ARIMA(p, d, q): difference to stationarity, fit ARMA, integrate back. |
| `ARMA` | class | `(p=1, q=1)` | ARMA(p, q): autoregression plus a moving average of the errors. |
| `AutoETS` | class | `(season_length=1)` | Pick the exponential-smoothing model by information criterion (Hyndman, 2002). |
| `AutoRegressive` | class | `(p=1)` | AR(p): regress each value on the previous ``p``. |
| `BayesianStructuralTimeSeries` | class | `(season_length=1, level_var=None, slope_var=None, seasonal_var=None, obs_var=None)` | Forecast by tracking interpretable COMPONENTS with a Kalman filter |
| `BayesianVAR` | class | `(p=1, lam=0.1, theta=0.5, prior='minnesota')` | VAR that SHRINKS toward a random walk (Litterman's Minnesota prior, 1986). |
| `Croston` | class | `(alpha=0.1)` | Forecasting for INTERMITTENT demand (Croston, 1972). |
| `CrostonSBA` | class | `(alpha=0.1)` | Croston with the Syntetos-Boylan bias correction (Syntetos & Boylan, 2005). |
| `CrostonTSB` | class | `(alpha=0.1, beta=0.05)` | Croston that tracks a demand PROBABILITY, not an interval (Teunter, 2011). |
| `DeepAR` | class | `(lookback=10, hidden=32, epochs=300, lr=0.01, random_state=None)` | Forecast a whole predictive DISTRIBUTION, not a mean (Salinas et al., 2020). |
| `DynamicFactorModel` | class | `(n_factors=2, var_order=1)` | Compress many series into a few COMMON factors (Geweke, 1977). |
| `ExtendedKalmanFilter` | class | `(f, h, F_jac, H_jac, Q, R, x0, P0=None)` | Kalman for nonlinear dynamics, by linearising at each step. |
| `GARCH` | class | `()` | Model the VARIANCE, not the mean: volatility clustering (Bollerslev, 1986). |
| `Holt` | class | `(alpha=0.3, beta=0.1, damped=False, phi=0.98)` | Level + trend: forecasts a sloped line. |
| `HoltWinters` | class | `(season_length=12, alpha=0.3, beta=0.1, gamma=0.1, trend=True, seasonal='additive')` | Level + trend + season: the full triple exponential smoothing. |
| `KShape` | class | `(n_clusters=2, max_iter=50, random_state=None)` | Cluster series by SHAPE, ignoring shift and scale (Paparrizos & Gravano, 2015). |
| `KalmanEM` | class | `(max_iter=50, tol=1e-05)` | Learn a state-space model's NOISE levels from data (Shumway & Stoffer, 1982). |
| `KalmanFilter` | class | `(F, H, Q, R, x0=None, P0=None)` | The linear-Gaussian Kalman filter and RTS smoother. |
| `MSTL` | class | `(periods, iterations=2)` | Multiple seasonal-trend decomposition: peel off several cycles (Bandara, 2021). |
| `NBeats` | class | `(lookback=24, horizon=12, n_blocks=3, hidden=64, epochs=400, lr=0.005, random_state=None)` | Deep basis-expansion forecasting, no recurrence (Oreshkin et al., 2020). |
| `ParticleFilter` | class | `(transition, likelihood, n_particles=1000, init_sampler=None, random_state=None)` | A filter for when nothing is Gaussian: represent the state by samples. |
| `ProphetForecaster` | class | `(n_changepoints=10, seasonality=0, fourier_order=3)` | A trend that BENDS at changepoints, plus Fourier seasonality (Taylor, 2018). |
| `SARIMA` | class | `(order=(1, 0, 0), seasonal_order=(0, 0, 0, 12))` | Seasonal ARIMA: ARIMA that also models the SEASONAL rhythm (Box & Jenkins). |
| `SPOT` | class | `(q=0.001, init_quantile=0.95)` | Flag anomalies by fitting the TAIL, not the whole distribution (Siffer, 2017). |
| `SSA` | class | `(window=None, n_components=2)` | Singular Spectrum Analysis: decompose a series by SVD of its trajectory |
| `STL` | class | `(season_length=12, n_iter=2, trend_frac=0.5, seasonal_frac=0.75)` | Seasonal-Trend decomposition using LOESS. |
| `SimpleExponentialSmoothing` | class | `(alpha=0.3)` | Level only: a geometrically-weighted average of the past. |
| `TBATS` | class | `(periods=(12,), n_harmonics=3, box_cox_lambda=None, trend='linear', arma_order=(0, 0), method='innovations')` | Complex and MULTIPLE seasonality in one state space model (De Livera, 2011). |
| `Theta` | class | `(alpha=0.5)` | The Theta method -- the extrapolation that won the M3 competition |
| `UnscentedKalmanFilter` | class | `(f, h, Q, R, x0, P0=None, alpha=0.001, beta=2.0, kappa=0.0)` | Kalman for nonlinear dynamics WITHOUT linearising. |
| `VAR` | class | `(p=1)` | Vector autoregression: several series that predict EACH OTHER (Sims, 1980). |
| `VECM` | class | `()` | Model series that share a long-run EQUILIBRIUM (Engle & Granger, 1987). |
| `block_bootstrap` | function | `(series, block_size=10, n_boot=100, statistic=None, random_state=None)` | Resample a dependent series WITHOUT destroying its autocorrelation |
| `convergent_cross_mapping` | function | `(x, y, embed_dim=3, tau=1, lib_sizes=None, theiler=0)` | Detect nonlinear CAUSALITY from reconstructed attractors (Sugihara, 2012). |
| `dtw_barycenter_averaging` | function | `(series, n_iter=10)` | DBA: the average of a set of series under DYNAMIC TIME WARPING (Petitjean, 2011). |
| `fourier_features` | function | `(length, period, n_harmonics=3)` | Sine/cosine SEASONAL features for a given period (a Fourier basis). |
| `reconcile_forecasts` | function | `(base_forecasts, S, method='mint')` | Make hierarchical forecasts COHERENT -- the parts sum to the whole |
| `sax` | function | `(y, n_segments=8, alphabet_size=4)` | Symbolic Aggregate approXimation: turn a series into a short STRING |
| `seasonal_decompose` | function | `(x, season_length=12, model='additive')` | Classical decomposition into trend, seasonal and remainder. |
| `select_tbats` | function | `(y, periods=(12,), arma=True)` | Fit TBATS models with other parts, and return the one with the lowest AIC. |

---
[← nupyml.text](text.md) · [Home](../index.md) · [nupyml.topic →](topic.md)
