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
| `local_binary_pattern` | Texture. Invariant to a gain and an offset of the light |
| `graycomatrix`, `haralick_features` | Texture statistics |
| `gabor_kernel`, `gabor_features` | Gabor filter banks |
| `integral_image`, `rectangle_sum` | Constant-time box sums |
| `label`, `erosion`, `dilation`, `opening`, `closing` | Connected components and binary morphology |
| `border_following` | Outlines and their nesting |
| `hough_line`, `hough_circles` | Voting in parameter space |
| `hu_moments` | Invariant moments |
| `PCANet` | Filters learned from the images by PCA, then histograms of binary codes |

## Learned features with PCANet

`PCANet` learns its filters from the training images, with no labels and no gradient. Use it when you have a small set of grey images of one size that are roughly aligned, and give its output to a linear classifier.

```python
import numpy as np
from nupyml.datasets import load_digits
from nupyml.image import PCANet
from nupyml.pipeline import make_pipeline
from nupyml.svm import LinearSVC

digits = load_digits()
order = np.random.RandomState(0).permutation(len(digits.target))
train, test = order[:300], order[300:900]
X, y = digits.images / 16.0, digits.target

net = make_pipeline(PCANet(n_filters=(8, 8), patch_size=3, block_size=4), LinearSVC())
net.fit(X[train], y[train])
print(net.score(X[test], y[test]) > LinearSVC().fit(digits.data[train] / 16.0, y[train]).score(digits.data[test] / 16.0, y[test]))
# True
```

The output has `prod(n_filters[:-1]) * n_blocks * 2 ** n_filters[-1]` counts for each image, so each filter that you add to the last stage doubles its size.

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
| Face recognition | `LBPFaceRecognizer` |
| Motion | `lucas_kanade`, `horn_schunck` |
| Tracking | `MOSSETracker`, `SortTracker` |
| Segmentation | `slic`, `felzenszwalb`, `MeanShiftSegmentation`, `watershed`, `active_contour`, `graph_cut_segmentation` |
| Pyramids and resizing | `gaussian_pyramid`, `laplacian_pyramid`, `pyramid_reconstruct`, `seam_carving` |
| Denoising | `bilateral_filter`, `non_local_means`, `total_variation_denoise`, `anisotropic_diffusion` |
| Geometry | `estimate_homography`, `ransac_homography`, `fundamental_matrix`, `ransac_fundamental` |
| Detection | `HOGDetector`, `ViolaJones` |

## Find one kind of object

`HOGDetector` learns from small pictures of one size. Some show the object and the others show background. The larger label is the object. `detect` then scores each window of a large image at several sizes, and gives one box for each object. Use it for one rigid, upright object when you have a few hundred pictures and no GPU.

```python
import numpy as np
from nupyml.image import HOGDetector

rng = np.random.default_rng(0)
y, x = np.mgrid[:16, :16] - 7.5
disc = (np.hypot(x, y) < 5).astype(float)
windows = rng.normal(0, 0.1, (40, 16, 16))
labels = np.arange(40) % 2
windows[labels == 1] += disc

det = HOGDetector(pixels_per_cell=(4, 4), stride=4, C=1.0).fit(windows, labels)
scene = rng.normal(0, 0.1, (48, 64))
scene[20:36, 32:48] += disc
boxes, scores = det.detect(scene)
print(boxes[0])
# [32. 20. 48. 36.]
```

Give `negative_images`, large pictures without the object, to `fit`. The detector scans them, adds its false detections to the background windows and trains again. All these windows stay in memory, so large pictures at a small `stride` need much memory. The image is not enlarged, so the detector does not find an object smaller than the window. It scores each window from the pixels of that window only, so `decision_function` of a cut-out window gives the score that `detect` uses at full size.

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

## Track many objects

A detector finds boxes in one frame and gives them no identity. `SortTracker` predicts where each box goes, pairs the predictions with the new boxes and gives each object an id. It reads no pixels, so use it after any detector and `non_max_suppression`. Call `update` for each frame, also for a frame with no detection. An object gets its id after `min_hits` more frames with a detection. An object that stays hidden for more than `max_age` frames comes back with a new id.

```python
from nupyml.image import SortTracker

tracker = SortTracker(min_hits=2)
for t in range(5):
    boxes, ids = tracker.update([[10 * t, 0, 10 * t + 20, 40],
                                 [200 - 10 * t, 80, 220 - 10 * t, 120]])
print(ids, tracker.n_ids_)
# [0 1] 2
```

## Notes on filters and segmentation

- The denoisers read no pixel from outside the image. `anisotropic_diffusion` keeps the mean of the image.
- `total_variation_denoise` minimises `0.5 * ||u - f||^2 + weight * TV(u)`. This is the energy of `denoise_tv_chambolle` in scikit-image. More iterations bring the result closer to the minimum. Keep `step` below 0.25.
- `slic` takes grey and colour images, and each label is one connected region. `compactness` is in the units of the image. The default of 0.1 fits an image in [0, 1]. For CIELAB or 0 to 255, pass 10.
- `watershed` divides a flat area between the markers by distance.
- A positive `balloon` force makes the curve of `active_contour` grow. A negative force makes it shrink.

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

---
[← Encoders and feature engineering](encoders.md) · [Home](../index.md) · [Imbalanced data and recommenders →](imbalance-and-recommenders.md)
