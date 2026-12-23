# nupyml.image
<!-- agent-hint
covers: public classes and functions of nupyml.image, with signatures
source: nupyml/image/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

4 classes and 46 functions. Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `BagOfVisualWords` | class | `(vocab_size=32, patch=8, stride=8, random_state=None)` | Represent an image as a HISTOGRAM of quantised local features (Sivic, 2003). |
| `MOSSETracker` | class | `(sigma=2.0, learning_rate=0.125, regularization=0.1, n_perturbations=8, perturbation=0.1, psr_threshold=7.0, random_state=None)` | Track one object with a MOSSE correlation filter (Bolme et al., 2010). |
| `MeanShiftSegmentation` | class | `(spatial_radius=2.0, color_radius=0.3, max_iter=20)` | Segment by finding MODES in colour+position space (Comaniciu & Meer, 2002). |
| `ViolaJones` | class | `(window=24, n_rounds=30, step=4)` | Detect objects with a boosted cascade of Haar features (Viola & Jones, 2001). |
| `active_contour` | function | `(image, init_snake, alpha=0.1, beta=0.1, gamma=0.1, w_edge=1.0, balloon=0.0, n_iter=200)` | A contour that RELAXES onto an edge (Kass, Witkin & Terzopoulos, 1988). |
| `anisotropic_diffusion` | function | `(image, n_iter=20, kappa=0.1, gamma=0.2)` | Diffusion that STOPS at edges (Perona & Malik, 1990). |
| `bilateral_filter` | function | `(image, spatial_sigma=2.0, range_sigma=0.1, radius=3)` | Smooth noise but KEEP edges, by weighting on intensity too (Tomasi, 1998). |
| `blob_detection` | function | `(image, min_sigma=1.0, max_sigma=8.0, n_scales=10, threshold=0.05)` | Find bright regions across SCALE (Lindeberg, 1998). |
| `canny` | function | `(image, sigma=1.0, low=0.1, high=0.2)` | Canny edge detector: thin, connected edges via NMS + hysteresis. |
| `chamfer_distance_transform` | function | `(binary)` | Distance from each pixel to the nearest FOREGROUND pixel (two-pass chamfer). |
| `closing` | function | `(binary, selem=None)` | Dilation then erosion: fill small holes, keep the outer shape. |
| `corner_peaks` | function | `(response, min_distance=3, threshold_rel=0.1)` | Corner coordinates from a Harris response: threshold + local-max NMS. |
| `dilation` | function | `(binary, selem=None)` | Grow foreground: a pixel turns on if ANY neighbour is on. |
| `erosion` | function | `(binary, selem=None)` | Shrink foreground: a pixel survives only if ALL its neighbours are on. |
| `estimate_homography` | function | `(src, dst)` | The 3x3 projective map from >=4 point correspondences, via the DLT. |
| `fast_corners` | function | `(image, threshold=0.15, n_contiguous=9)` | Detect corners with a cheap SEGMENT TEST (Rosten & Drummond, 2006). |
| `felzenszwalb` | function | `(image, scale=100.0, sigma=0.5, min_size=20)` | Graph-based segmentation with an adaptive merge criterion (Felzenszwalb, 2004). |
| `fundamental_matrix` | function | `(pts1, pts2)` | The epipolar relation between two views: the normalised 8-POINT algorithm |
| `gabor_features` | function | `(image, frequencies=(0.1, 0.2, 0.4), n_orientations=4)` | Filter an image with a Gabor bank; return the (mean, std) of each response. |
| `gabor_kernel` | function | `(frequency, theta=0.0, sigma=None, size=None)` | A Gabor filter: a sinusoid windowed by a Gaussian -- an oriented edge/bar |
| `gaussian_pyramid` | function | `(image, levels=4, sigma=1.0)` | A stack of the image at HALVING resolutions (Burt & Adelson, 1983). |
| `graph_cut_segmentation` | function | `(image, fg_seeds, bg_seeds, sigma=0.1, lam=2.0)` | Globally-optimal binary segmentation by MINIMUM CUT (Boykov & Jolly, 2001). |
| `graycomatrix` | function | `(image, distance=1, angle=0.0, levels=8)` | Gray-Level Co-occurrence Matrix: how often gray-level PAIRS co-occur. |
| `haralick_features` | function | `(glcm)` | Summarise a GLCM into interpretable texture scalars (Haralick, 1973). |
| `harris_corners` | function | `(image, k=0.04, sigma=1.0, threshold=0.01)` | Harris corner detector: find points where intensity varies in BOTH directions. |
| `histogram_of_oriented_gradients` | function | `(image, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2))` | HOG: describe local shape by the DISTRIBUTION of gradient directions. |
| `horn_schunck` | function | `(frame1, frame2, alpha=1.0, n_iter=100)` | DENSE optical flow with a global smoothness prior (Horn & Schunck, 1981). |
| `hough_circles` | function | `(image, radii, threshold=0.4, edge_percentile=90)` | Vote for CIRCLES in an accumulator (Duda & Hart, 1972). |
| `hough_line` | function | `(edges, n_angles=180)` | Hough transform: find straight lines by VOTING in parameter space. |
| `hu_moments` | function | `(image)` | Seven shape descriptors invariant to translation, rotation, scale (Hu, 1962). |
| `integral_image` | function | `(image)` | Summed-area table: pre-compute so ANY rectangle's sum is O(1). |
| `label` | function | `(binary, connectivity=1)` | Connected-component labelling: give each blob of True pixels its own id. |
| `laplacian_pyramid` | function | `(image, levels=4, sigma=1.0)` | The DETAIL lost at each pyramid level -- and it inverts exactly. |
| `local_binary_pattern` | function | `(image, n_points=8, radius=1)` | LBP: describe texture by comparing each pixel to its ring of neighbours. |
| `lucas_kanade` | function | `(img1, img2, points, window=5)` | Sparse Lucas-Kanade optical flow: track points between two frames. |
| `match_descriptors` | function | `(desc1, desc2, max_ratio=0.8)` | Match two sets of binary descriptors by Hamming distance + ratio test. |
| `match_template` | function | `(image, template)` | Locate a template by NORMALISED cross-correlation. |
| `non_local_means` | function | `(image, patch_radius=2, search_radius=5, h=0.1)` | Denoise by averaging SIMILAR PATCHES from across the image (Buades, 2005). |
| `non_max_suppression` | function | `(boxes, scores, iou_threshold=0.5)` | Greedy NMS: keep the highest-scoring box, drop those that overlap it. |
| `opening` | function | `(binary, selem=None)` | Erosion then dilation: remove small objects, keep large ones' shape. |
| `orb_descriptors` | function | `(image, keypoints=None, n_keypoints=50, patch=15, n_bits=256, random_state=0)` | Oriented FAST + rotated BRIEF: fast BINARY descriptors (Rublee, 2011). |
| `pyramid_reconstruct` | function | `(lap)` | Rebuild the image from its Laplacian pyramid. |
| `ransac_fundamental` | function | `(pts1, pts2, threshold=1.0, n_iter=500, random_state=None)` | Fit the fundamental matrix robustly to outlier correspondences. |
| `ransac_homography` | function | `(src, dst, threshold=3.0, n_iter=1000, random_state=None)` | Fit a homography ROBUSTLY, rejecting outlier matches (Fischler & Bolles, 1981). |
| `rectangle_sum` | function | `(ii, y0, x0, y1, x1)` | Sum over the inclusive rectangle [y0:y1, x0:x1] from an integral image. |
| `seam_carving` | function | `(image, n_seams, axis=1)` | Resize by removing the least important PATHS of pixels (Avidan, 2007). |
| `sift` | function | `(image, n_octaves=3, n_scales=3, sigma=1.6, contrast_threshold=0.03, n_keypoints=100)` | Scale-invariant keypoints and descriptors (Lowe, 2004). |
| `slic` | function | `(image, n_segments=50, compactness=0.1, n_iter=10)` | SLIC superpixels: cluster pixels into compact, uniform regions |
| `total_variation_denoise` | function | `(image, weight=0.1, n_iter=100, step=0.2)` | Denoise by making the gradient SPARSE (Rudin-Osher-Fatemi, 1992). |
| `watershed` | function | `(image, markers, mask=None)` | Flood the intensity landscape from seed MARKERS until basins meet |

---
[← nupyml.hmm](hmm.md) · [Home](../index.md) · [nupyml.imbalance →](imbalance.md)
