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
| `border_following` | Outlines and their nesting |
| `hough_line`, `hough_circles` | Voting in parameter space |
| `hu_moments` | Invariant moments |

## Outlines and nesting

`border_following` gives the outline of each part of a mask and of each hole. `parent` tells which outline directly surrounds each one. Use it when the shape or the nesting of a part is important. `label` gives only the parts. This example is a square ring with a dot in its hole.

```python
import numpy as np
from nupyml.image import border_following

mask = np.zeros((7, 7), dtype=bool)
mask[1:6, 1:6] = True
mask[2:5, 2:5] = False
mask[3, 3] = True
borders, parent, is_hole = border_following(mask)
print([len(b) for b in borders])
print(parent.tolist(), is_hole.tolist())
# [16, 12, 1]
# [-1, 0, 1] [False, True, False]
```

Each border is an array of (row, column) pixels in walking order. A parent of -1 is the frame of the image. Foreground is 8-connected and background is 4-connected.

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
| Segmentation | `slic`, `felzenszwalb`, `MeanShiftSegmentation`, `watershed`, `active_contour`, `graph_cut_segmentation` |
| Pyramids and resizing | `gaussian_pyramid`, `laplacian_pyramid`, `pyramid_reconstruct`, `seam_carving` |
| Denoising | `bilateral_filter`, `non_local_means`, `total_variation_denoise`, `anisotropic_diffusion` |
| Geometry | `estimate_homography`, `ransac_homography`, `fundamental_matrix`, `ransac_fundamental` |
| Detection | `ViolaJones` |

## Notes on filters and segmentation

- The denoisers read no pixel from outside the image. `anisotropic_diffusion` keeps the mean of the image.
- `total_variation_denoise` minimises `0.5 * ||u - f||^2 + weight * TV(u)`. This is the energy of `denoise_tv_chambolle` in scikit-image. More iterations bring the result closer to the minimum. Keep `step` below 0.25.
- `slic` takes grey and colour images, and each label is one connected region. `compactness` is in the units of the image. The default of 0.1 fits an image in [0, 1]. For CIELAB or 0 to 255, pass 10.
- `watershed` divides a flat area between the markers by distance.
- A positive `balloon` force makes the curve of `active_contour` grow. A negative force makes it shrink.

---
[← Encoders and feature engineering](encoders.md) · [Home](../index.md) · [Imbalanced data and recommenders →](imbalance-and-recommenders.md)
