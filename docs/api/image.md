# nupyml.image
<!-- agent-hint
covers: public classes and functions of nupyml.image, with signatures
source: nupyml/image/__init__.py
generated: docs/api/generate.py
verify: PYTHONPATH=. python docs/api/generate.py --check
see: index.md
-->

Read the docstring of each name for its parameters.

| Name | Kind | Signature | Summary |
| :--- | :--- | :--- | :--- |
| `BagOfVisualWords` | class | `(vocab_size=32, patch=8, stride=8, random_state=None)` | Represent an image as a HISTOGRAM of quantised local features (Sivic, 2003). |
| `GaussianMixtureBackground` | class | `(n_components=3, learning_rate=0.01, match_sigmas=2.5, background_ratio=0.7, initial_variance=0.004, min_variance=0.0002, complexity_prior=0.0)` | Several normal distributions for each pixel, for a background that changes. |
| `HOGDetector` | class | `(orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), C=0.01, stride=8, scale=1.2, iou_threshold=0.3)` | Sliding-window detector: HOG and a linear SVM (Dalal & Triggs, 2005). |
| `LBPFaceRecognizer` | class | `(n_points=8, radius=2, grid=(7, 7), weights=None)` | Name a face by the nearest gallery face in grids of LBP histograms. |
| `MOSSETracker` | class | `(sigma=2.0, learning_rate=0.125, regularization=0.1, n_perturbations=8, perturbation=0.1, psr_threshold=7.0, random_state=None)` | Track one object with a MOSSE correlation filter (Bolme et al., 2010). |
| `MeanShiftSegmentation` | class | `(spatial_radius=2.0, color_radius=0.3, max_iter=20)` | Segment by finding MODES in colour+position space (Comaniciu & Meer, 2002). |
| `MotionHistory` | class | `(duration=15, threshold=0.1)` | One image that shows where something moved, and how long ago. |
| `PCANet` | class | `(n_filters=(8, 8), patch_size=7, block_size=7, block_overlap=0.5, image_shape=None)` | Image features from stacked PCA filters, binary hashing and histograms. |
| `SingleGaussianBackground` | class | `(learning_rate=0.05, threshold=3.0, initial_variance=0.004, min_variance=0.0002)` | One normal distribution for each pixel of the empty scene. |
| `SortTracker` | class | `(max_age=1, min_hits=3, iou_threshold=0.3)` | Online multi-object tracker SORT (Bewley et al., 2016). |
| `ViolaJones` | class | `(window=24, n_rounds=30, step=4)` | Detect objects with a boosted cascade of Haar features (Viola & Jones, 2001). |
| `active_contour` | function | `(image, init_snake, alpha=0.1, beta=0.1, gamma=0.1, w_edge=1.0, balloon=0.0, n_iter=200)` | A contour that RELAXES onto an edge (Kass, Witkin & Terzopoulos, 1988). |
| `anisotropic_diffusion` | function | `(image, n_iter=20, kappa=0.1, gamma=0.2)` | Diffusion that STOPS at edges (Perona & Malik, 1990). |
| `area_opening` | function | `(image, area, connectivity=8)` | Lower each bright part until it covers at least ``area`` pixels. |
| `average_hash` | function | `(image, hash_size=8)` | One bit for each cell of a small copy: brighter than the mean or not. |
| `bernsen_threshold` | function | `(image, window=31, contrast_min=None)` | The midpoint of the lowest and highest level in a window around each pixel. |
| `bilateral_filter` | function | `(image, spatial_sigma=2.0, range_sigma=0.1, radius=3)` | Smooth noise but KEEP edges, by weighting on intensity too (Tomasi, 1998). |
| `black_tophat` | function | `(image, footprint=3)` | The closing minus the image: small dark details on any background. |
| `blob_detection` | function | `(image, min_sigma=1.0, max_sigma=8.0, n_scales=10, threshold=0.05)` | Find bright regions across SCALE (Lindeberg, 1998). |
| `block_matching` | function | `(frame1, frame2, block_size=16, search_radius=7)` | For each block of ``frame1``, the shift that finds it again in ``frame2``. |
| `block_mean_hash` | function | `(image, hash_size=16, size=256)` | Mean of each block of a normalised copy, above the median of the means or not. |
| `border_following` | function | `(binary)` | Outlines of a binary image and their nesting (Suzuki and Abe, 1985). |
| `bradley_threshold` | function | `(image, window=None, t=0.15)` | The window mean lowered by the fraction ``t``, from an integral image. |
| `canny` | function | `(image, sigma=1.0, low=0.1, high=0.2)` | Canny edge detector: thin, connected edges via NMS + hysteresis. |
| `chamfer_distance_transform` | function | `(binary)` | Distance from each pixel to the nearest FOREGROUND pixel (two-pass chamfer). |
| `clahe` | function | `(image, clip_limit=2.0, tiles=(8, 8), n_bins=None)` | Equalisation in tiles, with a limit on how much the contrast may grow. |
| `closing` | function | `(binary, selem=None)` | Dilation then erosion: fill small holes, keep the outer shape. |
| `corner_peaks` | function | `(response, min_distance=3, threshold_rel=0.1)` | Corner coordinates from a Harris response: threshold + local-max NMS. |
| `difference_hash` | function | `(image, hash_size=8)` | One bit for each pair of neighbours in a row: brighter to the right or not. |
| `dilation` | function | `(binary, selem=None)` | Grow foreground: a pixel turns on if ANY neighbour is on. |
| `equalize_histogram` | function | `(image, n_bins=None)` | Remap the levels so that they spread evenly over the whole range. |
| `erosion` | function | `(binary, selem=None)` | Shrink foreground: a pixel survives only if ALL its neighbours are on. |
| `estimate_homography` | function | `(src, dst)` | The 3x3 projective map from >=4 point correspondences, via the DLT. |
| `fast_corners` | function | `(image, threshold=0.15, n_contiguous=9)` | Detect corners with a cheap SEGMENT TEST (Rosten & Drummond, 2006). |
| `felzenszwalb` | function | `(image, scale=100.0, sigma=0.5, min_size=20)` | Graph-based segmentation with an adaptive merge criterion (Felzenszwalb, 2004). |
| `fundamental_matrix` | function | `(pts1, pts2)` | The epipolar relation between two views: the normalised 8-POINT algorithm |
| `gabor_features` | function | `(image, frequencies=(0.1, 0.2, 0.4), n_orientations=4)` | Filter an image with a Gabor bank; return the (mean, std) of each response. |
| `gabor_kernel` | function | `(frequency, theta=0.0, sigma=None, size=None)` | A Gabor filter: a sinusoid windowed by a Gaussian -- an oriented edge/bar |
| `gamma_correction` | function | `(image, gamma, gain=1.0)` | ``gain * image ** gamma`` on the range of the image, clipped to it. |
| `gaussian_pyramid` | function | `(image, levels=4, sigma=1.0)` | A stack of the image at HALVING resolutions (Burt & Adelson, 1983). |
| `gradient_magnitude_similarity` | function | `(reference, image, pooling='deviation')` | Likeness of the edge strength of two images, pixel by pixel. |
| `graph_cut_segmentation` | function | `(image, fg_seeds, bg_seeds, sigma=0.1, lam=2.0)` | Globally-optimal binary segmentation by MINIMUM CUT (Boykov & Jolly, 2001). |
| `gray_to_rgb` | function | `(image)` | Three equal channels from one gray channel. |
| `graycomatrix` | function | `(image, distance=1, angle=0.0, levels=8)` | Gray-Level Co-occurrence Matrix: how often gray-level PAIRS co-occur. |
| `grey_closing` | function | `(image, footprint=3)` | Dilation then erosion: fills dark details smaller than the footprint. |
| `grey_dilation` | function | `(image, footprint=3)` | The maximum over the reflected footprint: bright details grow. |
| `grey_erosion` | function | `(image, footprint=3)` | The minimum of the neighbours: bright details shrink. |
| `grey_opening` | function | `(image, footprint=3)` | Erosion then dilation: removes bright details smaller than the footprint. |
| `hamming_distance` | function | `(hash1, hash2)` | The number of bits that differ; each element is one bit, not a packed byte. |
| `haralick_features` | function | `(glcm)` | Summarise a GLCM into interpretable texture scalars (Haralick, 1973). |
| `harris_corners` | function | `(image, k=0.04, sigma=1.0, threshold=0.01)` | Harris corner detector: find points where intensity varies in BOTH directions. |
| `histogram_of_oriented_gradients` | function | `(image, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2))` | HOG: describe local shape by the DISTRIBUTION of gradient directions. |
| `hit_or_miss` | function | `(binary, hit, miss=None)` | Pixels where ``hit`` fits the foreground and ``miss`` fits the background. |
| `horn_schunck` | function | `(frame1, frame2, alpha=1.0, n_iter=100)` | DENSE optical flow with a global smoothness prior (Horn & Schunck, 1981). |
| `hough_circles` | function | `(image, radii, threshold=0.4, edge_percentile=90)` | Vote for CIRCLES in an accumulator (Duda & Hart, 1972). |
| `hough_line` | function | `(edges, n_angles=180)` | Hough transform: find straight lines by VOTING in parameter space. |
| `hsv_to_rgb` | function | `(image)` | The inverse of ``rgb_to_hsv`` (Smith, 1978). |
| `hu_moments` | function | `(image)` | Seven shape descriptors invariant to translation, rotation, scale (Hu, 1962). |
| `integral_image` | function | `(image)` | Summed-area table: pre-compute so ANY rectangle's sum is O(1). |
| `intermeans_threshold` | function | `(image, max_iter=1000)` | The threshold that lies midway between the means of its two classes. |
| `lab_to_rgb` | function | `(lab)` | The inverse of ``rgb_to_lab``, clipped to [0, 1]. |
| `label` | function | `(binary, connectivity=1)` | Connected-component labelling: give each blob of True pixels its own id. |
| `laplacian_pyramid` | function | `(image, levels=4, sigma=1.0)` | The DETAIL lost at each pyramid level -- and it inverts exactly. |
| `local_binary_pattern` | function | `(image, n_points=8, radius=1)` | LBP: describe texture by comparing each pixel to its ring of neighbours. |
| `lucas_kanade` | function | `(img1, img2, points, window=5)` | Sparse Lucas-Kanade optical flow: track points between two frames. |
| `match_descriptors` | function | `(desc1, desc2, max_ratio=0.8)` | Match two sets of binary descriptors by Hamming distance + ratio test. |
| `match_template` | function | `(image, template)` | Locate a template by NORMALISED cross-correlation. |
| `max_entropy_threshold` | function | `(image, n_bins=256)` | The threshold with the largest sum of the entropies of the two classes. |
| `minimum_error_threshold` | function | `(image, n_bins=256)` | The threshold that best fits one normal distribution to each class. |
| `multi_otsu_thresholds` | function | `(image, n_classes=3, n_bins=256)` | ``n_classes - 1`` thresholds with the largest between-class variance. |
| `multiscale_structural_similarity` | function | `(reference, image, weights=(0.0448, 0.2856, 0.3001, 0.2363, 0.1333))` | SSIM over a pyramid of scales, which depends less on the viewing distance. |
| `niblack_threshold` | function | `(image, window=15, k=-0.2)` | ``mean + k * deviation`` in a window around each pixel. |
| `non_local_means` | function | `(image, patch_radius=2, search_radius=5, h=0.1)` | Denoise by averaging SIMILAR PATCHES from across the image (Buades, 2005). |
| `non_max_suppression` | function | `(boxes, scores, iou_threshold=0.5)` | Greedy NMS: keep the highest-scoring box, drop those that overlap it. |
| `opening` | function | `(binary, selem=None)` | Erosion then dilation: remove small objects, keep large ones' shape. |
| `orb_descriptors` | function | `(image, keypoints=None, n_keypoints=50, patch=15, n_bits=256, random_state=0)` | Oriented FAST + rotated BRIEF: fast BINARY descriptors (Rublee, 2011). |
| `otsu_threshold` | function | `(image, n_bins=256)` | The threshold with the largest variance between the two classes. |
| `perceptual_hash` | function | `(image, hash_size=8, highfreq_factor=4)` | Low frequencies of the cosine transform: above their median or not. |
| `pyramid_reconstruct` | function | `(lap)` | Rebuild the image from its Laplacian pyramid. |
| `ransac_fundamental` | function | `(pts1, pts2, threshold=1.0, n_iter=500, random_state=None)` | Fit the fundamental matrix robustly to outlier correspondences. |
| `ransac_homography` | function | `(src, dst, threshold=3.0, n_iter=1000, random_state=None)` | Fit a homography ROBUSTLY, rejecting outlier matches (Fischler & Bolles, 1981). |
| `reconstruction` | function | `(marker, mask, method='dilation', connectivity=8)` | Spread ``marker`` under (or over) ``mask`` until nothing changes. |
| `rectangle_sum` | function | `(ii, y0, x0, y1, x1)` | Sum over the inclusive rectangle [y0:y1, x0:x1] from an integral image. |
| `rgb_to_gray` | function | `(image)` | Luma ``0.299 R + 0.587 G + 0.114 B`` (ITU-R BT.601), in [0, 1]. |
| `rgb_to_hsv` | function | `(image)` | Hue, saturation and value, each in [0, 1]. A gray pixel has hue 0. |
| `rgb_to_lab` | function | `(image)` | CIELAB with the D65 white: L in [0, 100], a and b about -128 to 127. |
| `rgb_to_ycbcr` | function | `(image, full_range=True)` | Luma and two colour differences (ITU-R BT.601), in [0, 1]. |
| `running_minimum` | function | `(x, window, axis=-1)` | Minimum of each window of ``window`` samples, centred, along ``axis``. |
| `sauvola_threshold` | function | `(image, window=15, k=0.5, r=None)` | ``mean * (1 + k * (deviation / r - 1))`` in a window around each pixel. |
| `seam_carving` | function | `(image, n_seams, axis=1)` | Resize by removing the least important PATHS of pixels (Avidan, 2007). |
| `sift` | function | `(image, n_octaves=3, n_scales=3, sigma=1.6, contrast_threshold=0.03, n_keypoints=100)` | Scale-invariant keypoints and descriptors (Lowe, 2004). |
| `slic` | function | `(image, n_segments=50, compactness=0.1, n_iter=10)` | SLIC superpixels: cluster pixels into compact, uniform regions |
| `structural_similarity` | function | `(reference, image)` | Mean SSIM: likeness of luminance, contrast and structure in local windows. |
| `tenengrad` | function | `(image, threshold=0.0)` | Focus measure: the mean squared Sobel gradient above ``threshold``. |
| `total_variation_denoise` | function | `(image, weight=0.1, n_iter=100, step=0.2)` | Denoise by making the gradient SPARSE (Rudin-Osher-Fatemi, 1992). |
| `triangle_threshold` | function | `(image, n_bins=256)` | The level farthest below the line from the histogram peak to its long tail. |
| `universal_quality_index` | function | `(reference, image, window=8)` | Correlation, mean and contrast likeness in sliding windows, averaged. |
| `variance_of_laplacian` | function | `(image)` | Focus measure: the variance of the four-neighbour Laplacian. |
| `watershed` | function | `(image, markers, mask=None)` | Flood the intensity landscape from seed MARKERS until basins meet |
| `white_tophat` | function | `(image, footprint=3)` | The image minus its opening: small bright details on any background. |
| `wolf_jolion_threshold` | function | `(image, window=15, k=0.5)` | Sauvola's rule, normalised by the darkest level and the largest deviation. |
| `ycbcr_to_rgb` | function | `(image, full_range=True)` | The inverse of ``rgb_to_ycbcr``. The result is not clipped to [0, 1]. |
| `yen_threshold` | function | `(image, n_bins=256)` | The threshold with the largest entropic correlation of the two classes. |

---
[← nupyml.hmm](hmm.md) · [Home](../index.md) · [nupyml.imbalance →](imbalance.md)
