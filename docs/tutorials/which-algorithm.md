# Which algorithm for which task
<!-- agent-hint
covers: the choice between algorithms that do the same task: text, speech, refusal, calibration, images, graphs, streams and the comparison of models
source: the docstrings of the named classes and functions
generated: no
verify: PYTHONPATH=. python -m pytest tests/test_docs.py -q
see: linear-models.md
-->

Several algorithms can do one task. This page tells you which one to start with and when to change to another. The docstring of each name gives its limits and its source.

## Example

The mean of a signal rises by 1.5 standard deviations and stays there. `shewhart_chart` looks at one sample at a time and misses the shift. `ewma_chart` averages the past and gives its first alarm after sample 40.

```python
import numpy as np
from nupyml.changepoint import ewma_chart, shewhart_chart

signal = np.tile([-1.0, 1.0], 40)
signal[40:] += 1.5
print(len(shewhart_chart(signal, mean=0.0, std=1.0)[0]))
print(bool(ewma_chart(signal, mean=0.0, std=1.0)[0][0] >= 40))
# 0
# True
```

## Text

| Task | Start with | Change to |
| :--- | :--- | :--- |
| Classify texts with few or short examples | `linear_model.NBSVMClassifier` on word counts | `text.GzipClassifier` for a small set and no features. Each prediction compresses the text with every training text |
| Learn from a stream of texts | `PassiveAggressiveClassifier`, which needs no learning rate | `AROWClassifier` or `SCWClassifier` when some labels are wrong. `WinnowClassifier` when most of many features are noise |
| Identify the language | `LanguageDetector` | `HeLI` for close languages, short texts and two languages in one text. `LangID` when the text is of another kind than the training text |
| Join the forms of a word | `snowball_stem`, for six languages | `porter_stem` for the earlier English algorithm. `rslp_stem` for the RSLP rules of Portuguese |
| Find a name that was written by ear | `double_metaphone` | `cologne_phonetics` for German names. `nysiis` for one key for each surname |
| Find a name that was heard, in IPA | `nearest_names` | `phonetic_distance` to compare two words |
| Rank documents | `topic.BM25` | `BM25Plus` when document lengths differ much. `BM25F` for documents with fields. `QueryLikelihood` as the first pass of `rm3` |
| Join several rankings | `reciprocal_rank_fusion` | `maximal_marginal_relevance` when the head of one ranking repeats itself |
| Find the words that separate two corpora | `log_odds_dirichlet` | `log_likelihood_ratio` when you need a significance limit for one word |
| Find topic changes in a text | `text_tiling`, which works on words | `c99` when the text has sentences and you know the number of topics |

The [text page](text-and-topics.md) has an example for each group.

## Speech

| Task | Start with | Change to |
| :--- | :--- | :--- |
| Cut one word out of a quiet recording | `signal.detect_endpoints`, from 20 dB SNR | `StatisticalVAD` in noise. It needs some frames of the noise |
| Follow noise that changes | `MCRANoiseTracker`, also as `noise_power` of `StatisticalVAD` | `UnbiasedMMSENoiseTracker` when the delay must be short. It reads about 1 dB low in steady noise |
| Lower the noise under speech | `OMLSAEnhancer` between `stft` and `istft` | |
| Remove the echo of a loudspeaker | `KalmanEchoCanceller` when the user can talk over it | `MultidelayEchoCanceller` for a long path at a low cost. `NLMSEchoCanceller` for a short path |
| Features for a recogniser | `mfcc`, then `delta` and `cmvn` | `PCEN` when the loudness or the distance of the speaker changes |
| Find a known word or gesture in a stream | `sequence.SPRING` with a `threshold` | |
| Pitch of one voice | `yin` | A higher `threshold` for a noisy signal |
| Decode a CTC network | `nn.ctc_greedy_decode` | `nn.CTCBeamSearch` when the text must follow a language model or hold rare names |

The [reading guide](../06-reading-guide.md#an-audio-front-end) joins these parts into an audio front end.

## Refuse an input

A refusal answers one of two questions. Is the prediction likely to be wrong? Is the input unlike the training data?

| Situation | Class |
| :--- | :--- |
| The probabilities are calibrated, and a refusal has a known cost | `anomaly.ChowRejector` |
| You need a baseline from the probabilities of a classifier | `MaxSoftmaxRejector` |
| The error rate of the accepted input must stay under a limit | `SelectiveRejector`. The bound holds only for input from the same distribution |
| The input can be unknown, and each class is roughly Gaussian | `MahalanobisRejector` |
| The input can be unknown, and the classes have no known shape | `DeepKNNRejector`, on the features of a network. It compares directions only, not lengths |
| Another class can be nearer than the predicted one | `TrustScoreRejector` |

## Correct the probabilities

| Situation | Class or function |
| :--- | :--- |
| A network that is too sure of all classes alike | `calibration.TemperatureScaling` |
| Three or more classes that need a correction each | `DirichletCalibration` |
| Two classes, and the number of bins is unclear | `BBQCalibration` |
| A limit on the expected loss, on average over calibration sets | `conformal_risk_control` |
| A limit on the expected loss of the threshold that you deploy, with probability `1 - delta` | `rcps_threshold`. `learn_then_test` when the loss does not fall with the parameter |

## Tables with few samples or with codes

| Situation | Class |
| :--- | :--- |
| Too few samples in a class for `QuadraticDiscriminantAnalysis` | `discriminant.RegularizedDiscriminantAnalysis` |
| Categories that depend on each other | `naive_bayes.AODE`, which searches no structure. `TreeAugmentedNB` when each feature depends mainly on one other |
| A small, fast model of prototypes | `neighbors.GLVQClassifier`, which has a cost function. `LVQClassifier` for the rules of Kohonen |
| Wrong labels in the training data of a neighbour model | `imbalance.EditedNearestNeighbours`, then `CondensedNearestNeighbour` to make the set small |

## Images

| Task | Start with | Change to |
| :--- | :--- | :--- |
| Split bright from dark in even light | `otsu_threshold` | `triangle_threshold` for few bright spots. `minimum_error_threshold` when the two modes differ much in size or spread. `multi_otsu_thresholds` for more than two classes |
| Split bright from dark in uneven light | `bradley_threshold`, for camera frames | `sauvola_threshold` for text on stained pages. `wolf_jolion_threshold` for text of low contrast |
| Find moving things with a fixed camera | `SingleGaussianBackground`, for a steady indoor scene | `GaussianMixtureBackground` when leaves, screens or lamps flicker |
| Recognise an image that was seen before | `difference_hash` | `perceptual_hash` when the copy has noise or strong blur |
| Improve a dim image | `equalize_histogram` | `clahe` when a large area of one level makes the noise visible |
| Judge a copy against its original | `structural_similarity` | `multiscale_structural_similarity` when the viewing distance varies. `gradient_magnitude_similarity` when it must be cheap |
| Find the sharpest view of one scene | `variance_of_laplacian` | `tenengrad` with a `threshold` when there is noise |

## Graphs

| Task | Start with | Change to |
| :--- | :--- | :--- |
| Classify nodes | `gnn.SGC`, a fast baseline | `APPNP` to reach far nodes without equal results for all of them. `RGCNLayer` for several types of edge |
| Predict missing facts of a knowledge graph | `embed.ComplEx`, for symmetric and directed relations | `RotatE` when one relation is the sequence of two others. `TransE` for hierarchies and one-to-one relations. `DistMult` for symmetric relations only |

## Ratings and raters

| Situation | Function |
| :--- | :--- |
| All pairwise results are known at once | `ranking.bradley_terry`, or `plackett_luce` for rankings of more than two |
| Results arrive one at a time | `elo_update`. `glicko_update` also keeps an uncertainty. `trueskill_update` takes teams too |
| Persons answer items, or models solve benchmark examples | `rasch` |
| Two raters | `metrics.cohen_kappa_score` |
| The same number of raters for each item | `fleiss_kappa` |
| Some ratings are missing, or the values have an order | `krippendorff_alpha` |

## Streams, changes and tests

- The [stream sketches](other-families.md#stream-sketches) table gives a sketch for each question about a stream.
- The [change point page](survival-changepoint-copula.md) tells which chart or search finds which change.
- [Statistics and inference](../08-statistics.md#which-test-for-which-question) tells which test compares two models, several models or two groups.

---
[← Tutorials](index.md) · [Home](../index.md) · [Linear models and discriminant analysis →](linear-models.md)
