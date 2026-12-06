# Computer Vision & Image

This page enumerates every public name in nupyml for the subpackages below. Each name is exercised by the project test suite (see the linked test file); the one-liner is a pointer to the class/function docstring.


## `nupyml.image` — tested in `test/test_image.py`

- `histogram_of_oriented_gradients` — HOG: describe local shape by the DISTRIBUTION of gradient directions.
- `local_binary_pattern` — LBP: describe texture by comparing each pixel to its ring of neighbours.
- `graycomatrix` — Gray-Level Co-occurrence Matrix: how often gray-level PAIRS co-occur.
- `haralick_features` — Summarise a GLCM into interpretable texture scalars (Haralick, 1973).
- `gabor_kernel` — A Gabor filter: a sinusoid windowed by a Gaussian -- an oriented edge/bar
- `gabor_features` — Filter an image with a Gabor bank; return the (mean, std) of each response.
- `integral_image` — Summed-area table: pre-compute so ANY rectangle's sum is O(1).
- `rectangle_sum` — Sum over the inclusive rectangle [y0:y1, x0:x1] from an integral image.
- `label` — Connected-component labelling: give each blob of True pixels its own id.
- `erosion` — Shrink foreground: a pixel survives only if ALL its neighbours are on.
- `dilation` — Grow foreground: a pixel turns on if ANY neighbour is on.
- `opening` — Erosion then dilation: remove small objects, keep large ones' shape.
- `closing` — Dilation then erosion: fill small holes, keep the outer shape.
- `hough_line` — Hough transform: find straight lines by VOTING in parameter space.
- `harris_corners` — Harris corner detector: find points where intensity varies in BOTH directions.
- `corner_peaks` — Corner coordinates from a Harris response: threshold + local-max NMS.
- `canny` — Canny edge detector: thin, connected edges via NMS + hysteresis.
- `match_template` — Locate a template by NORMALISED cross-correlation.
- `lucas_kanade` — Sparse Lucas-Kanade optical flow: track points between two frames.
- `chamfer_distance_transform` — Distance from each pixel to the nearest FOREGROUND pixel (two-pass chamfer).
- `non_max_suppression` — Greedy NMS: keep the highest-scoring box, drop those that overlap it.
- `slic` — SLIC superpixels: cluster pixels into compact, uniform regions
- `gaussian_pyramid` — A stack of the image at HALVING resolutions (Burt & Adelson, 1983).
- `laplacian_pyramid` — The DETAIL lost at each pyramid level -- and it inverts exactly.
- `pyramid_reconstruct` — Rebuild the image from its Laplacian pyramid.
- `watershed` — Flood the intensity landscape from seed MARKERS until basins meet
- `active_contour` — A contour that RELAXES onto an edge (Kass, Witkin & Terzopoulos, 1988).
- `orb_descriptors` — Oriented FAST + rotated BRIEF: fast BINARY descriptors (Rublee, 2011).
- `match_descriptors` — Match two sets of binary descriptors by Hamming distance + ratio test.
- `BagOfVisualWords` — Represent an image as a HISTOGRAM of quantised local features (Sivic, 2003).
- `seam_carving` — Resize by removing the least important PATHS of pixels (Avidan, 2007).
- `sift` — Scale-invariant keypoints and descriptors (Lowe, 2004).
- `horn_schunck` — DENSE optical flow with a global smoothness prior (Horn & Schunck, 1981).
- `felzenszwalb` — Graph-based segmentation with an adaptive merge criterion (Felzenszwalb, 2004).
- `estimate_homography` — The 3x3 projective map from >=4 point correspondences, via the DLT.
- `ransac_homography` — Fit a homography ROBUSTLY, rejecting outlier matches (Fischler & Bolles, 1981).
- `ViolaJones` — Detect objects with a boosted cascade of Haar features (Viola & Jones, 2001).
- `fast_corners` — Detect corners with a cheap SEGMENT TEST (Rosten & Drummond, 2006).
- `blob_detection` — Find bright/dark regions across SCALE (Lindeberg, 1998).
- `hough_circles` — Vote for CIRCLES in an accumulator (Duda & Hart, 1972).
- `fundamental_matrix` — The epipolar relation between two views: the normalised 8-POINT algorithm
- `ransac_fundamental` — Fit the fundamental matrix robustly to outlier correspondences.
- `MeanShiftSegmentation` — Segment by finding MODES in colour+position space (Comaniciu & Meer, 2002).
- `bilateral_filter` — Smooth noise but KEEP edges, by weighting on intensity too (Tomasi, 1998).
- `non_local_means` — Denoise by averaging SIMILAR PATCHES from across the image (Buades, 2005).
- `total_variation_denoise` — Denoise by making the gradient SPARSE (Rudin-Osher-Fatemi, 1992).
- `anisotropic_diffusion` — Diffusion that STOPS at edges (Perona & Malik, 1990).
- `graph_cut_segmentation` — Globally-optimal binary segmentation by MINIMUM CUT (Boykov & Jolly, 2001).
- `hu_moments` — Seven shape descriptors invariant to translation, rotation, scale (Hu, 1962).

_Total public names on this page: 49._
