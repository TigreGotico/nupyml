"""Signal processing -- the 1-D counterpart to ``image``, feeding TSC and audio.

* ``wavelet`` -- the discrete wavelet transform (Haar, db2) and wavelet
  denoising: a time-frequency decomposition for transient, non-stationary signals
  where Fourier is blind to WHEN.
* ``spectral`` -- STFT and its inverse, spectrogram, mel-spectrogram, and MFCC: the short-time
  Fourier features underlying essentially all audio recognition.
* ``decompose`` -- Empirical Mode Decomposition (a data-adaptive basis), plus
  peak finding, the Hilbert amplitude envelope, and the zero-crossing rate.
* ``location`` -- the position of a source from its time differences of
  arrival at several sensors.
* ``entropy`` -- permutation entropy, a measure of how irregular a series is.

* Speech: ``features`` (deltas, CMVN), ``pcen``, ``lpc``, ``plp`` (with
  pre-emphasis and RASTA), ``endpoint`` and ``vad`` (speech or not), ``pitch``.

Only numpy and scipy are used.
"""
from .wavelet import dwt, idwt, wavelet_denoise
from .spectral import stft, istft, spectrogram, mel_spectrogram, mfcc
from .decompose import emd, find_peaks, envelope, zero_crossing_rate
from .features import delta, shifted_delta_cepstra, cmvn
from .pcen import PCEN
from .lpc import (levinson_durbin, lpc, lpc_to_cepstrum, real_cepstrum, lpc_to_lsf,
                  lsf_to_lpc)
from .plp import preemphasis, rasta_filter, plp
from .endpoint import detect_endpoints
from .vad import StatisticalVAD
from .pitch import yin
from .filters import butterworth, sos_filter, SOSFilter, filtfilt_sos, kaiser_fir
from .resample import resample_poly, Resampler
from .echo import NLMSEchoCanceller, MultidelayEchoCanceller, KalmanEchoCanceller
from .noise import (UnbiasedMMSENoiseTracker, MCRANoiseTracker, log_mmse_gain,
                    OMLSAEnhancer)
from .location import hyperbolic_location
from .entropy import permutation_entropy

__all__ = ["dwt", "idwt", "wavelet_denoise",
           "stft", "istft", "spectrogram", "mel_spectrogram", "mfcc",
           "emd", "find_peaks", "envelope", "zero_crossing_rate",
           "delta", "shifted_delta_cepstra", "cmvn",
           "PCEN", "levinson_durbin", "lpc", "lpc_to_cepstrum", "real_cepstrum",
           "lpc_to_lsf", "lsf_to_lpc",
           "preemphasis", "rasta_filter", "plp",
           "detect_endpoints", "StatisticalVAD", "yin",
           "butterworth", "sos_filter", "SOSFilter", "filtfilt_sos", "kaiser_fir",
           "resample_poly", "Resampler",
           "NLMSEchoCanceller", "MultidelayEchoCanceller", "KalmanEchoCanceller",
           "UnbiasedMMSENoiseTracker", "MCRANoiseTracker", "log_mmse_gain",
           "OMLSAEnhancer",
           "hyperbolic_location",
           "permutation_entropy"]
