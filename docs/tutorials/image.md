# Image processing and vision
<!-- agent-hint
covers: the image package: descriptors, filters, segmentation, detection, geometry, thresholds, morphology, colour, hashes, motion, contrast and quality scores
source: nupyml/image/
generated: no
verify: PYTHONPATH=. python -m pytest tests/test_docs.py -q
see: imbalance-and-recommenders.md
-->

The `image` package is the vision toolkit from before deep learning. Each descriptor is invariant to a chosen nuisance.

## Example

```python
import numpy as np
from nupyml.image import integral_image

img = np.arange(16, dtype=float).reshape(4, 4)
ii = integral_image(img)
print(ii[-1, -1], img.sum())
# 120.0 120.0
```

## Descriptors and structure

| Name | Notes |
| :--- | :--- |
| `histogram_of_oriented_gradients` | Shape. Invariant to contrast |
| `local_binary_pattern` | Texture. Invariant to monotonic lighting |
| `graycomatrix`, `haralick_features` | Texture statistics |
| `gabor_kernel`, `gabor_features` | Gabor filter banks |
| `integral_image`, `rectangle_sum` | Constant-time box sums |
| `label`, `erosion`, `dilation`, `opening`, `closing` | Connected components and binary morphology |
| `hough_line`, `hough_circles` | Voting in parameter space |
| `hu_moments` | Invariant moments |

## Features and geometry

| Group | Names |
| :--- | :--- |
| Corners and edges | `harris_corners`, `fast_corners`, `corner_peaks`, `canny`, `non_max_suppression`, `chamfer_distance_transform` |
| Keypoints | `sift`, `orb_descriptors`, `match_descriptors`, `blob_detection`, `BagOfVisualWords`, `match_template` |
| Motion | `lucas_kanade`, `horn_schunck` |
| Segmentation | `slic`, `felzenszwalb`, `MeanShiftSegmentation`, `watershed`, `active_contour`, `graph_cut_segmentation` |
| Pyramids and resizing | `gaussian_pyramid`, `laplacian_pyramid`, `pyramid_reconstruct`, `seam_carving` |
| Denoising | `bilateral_filter`, `non_local_means`, `total_variation_denoise`, `anisotropic_diffusion` |
| Geometry | `estimate_homography`, `ransac_homography`, `fundamental_matrix`, `ransac_fundamental` |
| Detection | `ViolaJones` |

## Pixels, frames and scores

| Group | Names |
| :--- | :--- |
| Global thresholds | `otsu_threshold`, `multi_otsu_thresholds`, `triangle_threshold`, `intermeans_threshold`, `max_entropy_threshold`, `minimum_error_threshold`, `yen_threshold` |
| Local thresholds | `niblack_threshold`, `sauvola_threshold`, `wolf_jolion_threshold`, `bernsen_threshold`, `bradley_threshold` |
| Grey-scale morphology | `grey_erosion`, `grey_dilation`, `grey_opening`, `grey_closing`, `white_tophat`, `black_tophat`, `hit_or_miss`, `running_minimum`, `reconstruction`, `area_opening` |
| Colour | `rgb_to_gray`, `gray_to_rgb`, `rgb_to_hsv`, `hsv_to_rgb`, `rgb_to_ycbcr`, `ycbcr_to_rgb`, `rgb_to_lab`, `lab_to_rgb` |
| Hashes | `average_hash`, `difference_hash`, `perceptual_hash`, `block_mean_hash`, `hamming_distance` |
| Fixed camera | `SingleGaussianBackground`, `GaussianMixtureBackground`, `MotionHistory`, `block_matching` |
| Contrast | `equalize_histogram`, `clahe`, `gamma_correction` |
| Quality | `variance_of_laplacian`, `tenengrad`, `structural_similarity`, `multiscale_structural_similarity`, `universal_quality_index`, `gradient_magnitude_similarity` |

A threshold `t` splits an image into `image > t` and the rest.

### Value ranges

An image is `uint8`, `uint16`, or float in [0, 1]. Colour, hash, motion and quality functions scale integers to [0, 1]. Contrast functions return the type that they get. Thresholds and morphology keep the units of the image.

- Where a function needs the range, other integer types raise `ValueError`.
- Quality scores, `block_matching`, contrast functions and the default range of `sauvola_threshold` and `bernsen_threshold` also refuse floats outside [0, 1].
- Colour functions, hashes and the streaming classes do not check floats.

```python
from nupyml.image import MotionHistory, otsu_threshold

frames = np.zeros((3, 24, 32), dtype=np.uint8)
frames[1, 5:10, 5:10] = 200
frames[2, 5:10, 8:13] = 200

history = MotionHistory(duration=10)
for frame in frames:
    recent = history.apply(frame)
print((frames[2] > otsu_threshold(frames[2])).sum(), recent.max(), history.motion_energy_.sum())
# 25 10.0 40
```

---
[← Encoders and feature engineering](encoders.md) · [Home](../index.md) · [Imbalanced data and recommenders →](imbalance-and-recommenders.md)
