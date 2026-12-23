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
| Segmentation | `slic`, `felzenszwalb`, `MeanShiftSegmentation`, `watershed`, `active_contour`, `graph_cut_segmentation` |
| Pyramids and resizing | `gaussian_pyramid`, `laplacian_pyramid`, `pyramid_reconstruct`, `seam_carving` |
| Denoising | `bilateral_filter`, `non_local_means`, `total_variation_denoise`, `anisotropic_diffusion` |
| Geometry | `estimate_homography`, `ransac_homography`, `fundamental_matrix`, `ransac_fundamental` |
| Detection | `ViolaJones` |
| Face recognition | `LBPFaceRecognizer` |

## Faces from LBP histograms

`LBPFaceRecognizer` (Ahonen, Hadid and Pietikainen, 2004) tells apart a few known people from a few pictures each. It cuts each face into a grid, counts the uniform local binary patterns of each region and takes the name of the nearest gallery face by chi-square distance. Give it grey images of one size that are cropped and aligned on the face. It does not find faces. `partial_fit` adds a face. The result is always a known name, so set a limit on `distances` to refuse a stranger.

```python
import numpy as np
from nupyml.image import LBPFaceRecognizer

rng = np.random.RandomState(0)
faces = rng.randint(30, 200, (2, 32, 32))          # two synthetic "faces"
again = faces + rng.randint(-5, 6, faces.shape)    # the same two with noise

model = LBPFaceRecognizer(grid=(4, 4)).fit(faces, ["ana", "bo"])
print(model.predict(again).tolist())
print(model.distances(again).argmin(axis=1).tolist())
# ['ana', 'bo']
# [0, 1]
```

## Notes on filters and segmentation

- The denoisers read no pixel from outside the image. `anisotropic_diffusion` keeps the mean of the image.
- `total_variation_denoise` minimises `0.5 * ||u - f||^2 + weight * TV(u)`. This is the energy of `denoise_tv_chambolle` in scikit-image. More iterations bring the result closer to the minimum. Keep `step` below 0.25.
- `slic` takes grey and colour images, and each label is one connected region. `compactness` is in the units of the image. The default of 0.1 fits an image in [0, 1]. For CIELAB or 0 to 255, pass 10.
- `watershed` divides a flat area between the markers by distance.
- A positive `balloon` force makes the curve of `active_contour` grow. A negative force makes it shrink.

---
[← Encoders and feature engineering](encoders.md) · [Home](../index.md) · [Imbalanced data and recommenders →](imbalance-and-recommenders.md)
