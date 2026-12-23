# Image processing and vision
<!-- agent-hint
covers: the image package: descriptors, filters, segmentation, detection and geometry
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
| `local_binary_pattern` | Texture. Invariant to a gain and an offset of the light |
| `graycomatrix`, `haralick_features` | Texture statistics |
| `gabor_kernel`, `gabor_features` | Gabor filter banks |
| `integral_image`, `rectangle_sum` | Constant-time box sums |
| `label`, `erosion`, `dilation`, `opening`, `closing` | Connected components and binary morphology |
| `hough_line`, `hough_circles` | Voting in parameter space |
| `hu_moments` | Invariant moments |

## Features and geometry

- `sift` and `orb_descriptors` return the strongest keypoints first. The descriptors turn with the image, and `sift` also follows its scale.
- `local_binary_pattern` interpolates the points of the circle that fall between pixels, as scikit-image does.
- `blob_detection` finds bright blobs. For dark blobs, pass `image.max() - image`.
- The `threshold` of `ransac_fundamental` and `ransac_homography` is a distance in the units of the points. The defaults are for pixels. For coordinates divided by the image width, divide the threshold too.

| Group | Names |
| :--- | :--- |
| Corners and edges | `harris_corners`, `fast_corners`, `corner_peaks`, `canny`, `non_max_suppression`, `chamfer_distance_transform` |
| Keypoints | `sift`, `orb_descriptors`, `match_descriptors`, `blob_detection`, `BagOfVisualWords`, `match_template` |
| Motion | `lucas_kanade`, `horn_schunck` |
| Tracking | `MOSSETracker` |
| Segmentation | `slic`, `felzenszwalb`, `MeanShiftSegmentation`, `watershed`, `active_contour`, `graph_cut_segmentation` |
| Pyramids and resizing | `gaussian_pyramid`, `laplacian_pyramid`, `pyramid_reconstruct`, `seam_carving` |
| Denoising | `bilateral_filter`, `non_local_means`, `total_variation_denoise`, `anisotropic_diffusion` |
| Geometry | `estimate_homography`, `ransac_homography`, `fundamental_matrix`, `ransac_fundamental` |
| Detection | `ViolaJones` |

## Track one object

`MOSSETracker` follows the object in a box through the frames of a video. `fit` learns a correlation filter from the first frame. `update` finds the object in the next frame and returns its box as `(x1, y1, x2, y2)`.

```python
import numpy as np
from nupyml.image import MOSSETracker

frame = np.random.RandomState(0).uniform(size=(64, 64))
tracker = MOSSETracker(random_state=0).fit(frame, (16, 16, 48, 48))
print(tracker.update(np.roll(frame, (3, -2), axis=(0, 1))))
print(tracker.found_)
# [14 19 46 51]
# True
```

The tracker is for one object that moves by a small part of its box between two frames: with the default parameters, about an eighth of the side of a box of 48 pixels or more, and less for a smaller box. The box keeps its size, so a large change of scale or rotation can lose the object. When the peak of the response is weak, `found_` is false, the box stays and the filter does not change. A box of less than about 32 pixels on a side gives a weak peak: set `psr_threshold` lower for it.

## Notes on filters and segmentation

- The denoisers read no pixel from outside the image. `anisotropic_diffusion` keeps the mean of the image.
- `total_variation_denoise` minimises `0.5 * ||u - f||^2 + weight * TV(u)`. This is the energy of `denoise_tv_chambolle` in scikit-image. More iterations bring the result closer to the minimum. Keep `step` below 0.25.
- `slic` takes grey and colour images, and each label is one connected region. `compactness` is in the units of the image. The default of 0.1 fits an image in [0, 1]. For CIELAB or 0 to 255, pass 10.
- `watershed` divides a flat area between the markers by distance.
- A positive `balloon` force makes the curve of `active_contour` grow. A negative force makes it shrink.

---
[← Encoders and feature engineering](encoders.md) · [Home](../index.md) · [Imbalanced data and recommenders →](imbalance-and-recommenders.md)
