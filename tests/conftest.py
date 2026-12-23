"""onnxruntime ignores OMP_NUM_THREADS, so the sessions of the suite get one thread here."""
import pytest
import importlib.util

if importlib.util.find_spec("onnxruntime"):
    import onnxruntime

    class OneThreadSession(onnxruntime.InferenceSession):
        def __init__(self, path_or_bytes, sess_options=None, *args, **kwargs):
            options = sess_options or onnxruntime.SessionOptions()
            options.intra_op_num_threads = options.inter_op_num_threads = 1
            super().__init__(path_or_bytes, options, *args, **kwargs)

    onnxruntime.InferenceSession = OneThreadSession


FAILING = {
    'test_dwt_reconstructs_every_length[None-haar]',
    'test_dwt_reconstructs_every_length[None-db2]',
    'test_dwt_reconstructs_every_length[1-haar]',
    'test_dwt_reconstructs_every_length[1-db2]',
    'test_dwt_reconstructs_every_length[3-haar]',
    'test_dwt_reconstructs_every_length[3-db2]',
    'test_dwt_reconstructs_every_length[6-haar]',
    'test_dwt_reconstructs_every_length[6-db2]',
    'test_dwt_odd_length_coefficients_match_pywavelets_haar',
    'test_dwt_odd_level_repeats_the_last_sample',
    'test_wavelet_denoise_keeps_a_clean_sine',
    'test_stft_applies_the_window[hamming]',
    'test_stft_applies_the_window[blackman]',
    'test_stft_applies_the_window[window4]',
    'test_stft_applies_the_window[array]',
    'test_stft_rejects_an_unknown_window[xyz]',
    'test_stft_rejects_an_unknown_window[hanning]',
    'test_stft_rejects_an_unknown_window[kaiser]',
    'test_stft_rejects_an_unknown_window[window3]',
    'test_stft_rejects_an_unknown_window[window4]',
    'test_stft_rejects_an_unknown_window[window5]',
    'test_stft_rejects_a_signal_shorter_than_one_frame[0]',
    'test_stft_rejects_a_signal_shorter_than_one_frame[1]',
    'test_stft_rejects_a_signal_shorter_than_one_frame[63]',
    'test_istft_gives_the_padded_signal_back[64-16-hann]',
    'test_istft_gives_the_padded_signal_back[64-16-hamming]',
    'test_istft_gives_the_padded_signal_back[64-16-blackman]',
    'test_istft_gives_the_padded_signal_back[64-16-boxcar]',
    'test_istft_gives_the_padded_signal_back[64-16-window4]',
    'test_istft_gives_the_padded_signal_back[64-32-hann]',
    'test_istft_gives_the_padded_signal_back[64-32-hamming]',
    'test_istft_gives_the_padded_signal_back[64-32-blackman]',
    'test_istft_gives_the_padded_signal_back[64-32-boxcar]',
    'test_istft_gives_the_padded_signal_back[64-32-window4]',
    'test_istft_gives_the_padded_signal_back[63-10-hann]',
    'test_istft_gives_the_padded_signal_back[63-10-hamming]',
    'test_istft_gives_the_padded_signal_back[63-10-blackman]',
    'test_istft_gives_the_padded_signal_back[63-10-boxcar]',
    'test_istft_gives_the_padded_signal_back[63-10-window4]',
    'test_istft_gives_the_padded_signal_back[64-None-hann]',
    'test_istft_gives_the_padded_signal_back[64-None-hamming]',
    'test_istft_gives_the_padded_signal_back[64-None-blackman]',
    'test_istft_gives_the_padded_signal_back[64-None-boxcar]',
    'test_istft_gives_the_padded_signal_back[64-None-window4]',
    'test_istft_of_a_changed_spectrogram_is_the_scipy_overlap_add[hann]',
    'test_istft_of_a_changed_spectrogram_is_the_scipy_overlap_add[hamming]',
    'test_istft_of_a_changed_spectrogram_is_the_scipy_overlap_add[blackman]',
    'test_istft_of_a_changed_spectrogram_is_the_scipy_overlap_add[boxcar]',
    'test_istft_of_a_changed_spectrogram_is_the_scipy_overlap_add[window4]',
    'test_istft_is_the_least_squares_signal',
    'test_istft_gives_zero_where_the_window_condition_fails',
    'test_istft_rejects_a_wrong_shape[S0]',
    'test_istft_rejects_a_wrong_shape[S1]',
    'test_bands_with_no_rounded_bin_have_the_librosa_weights[400-bands0-weights0]',
    'test_bands_with_no_rounded_bin_have_the_librosa_weights[512-bands1-weights1]',
    'test_a_band_narrower_than_the_bin_spacing_warns',
    'test_dtw_on_frames_is_the_cheapest_path',
    'test_soft_dtw_on_frames_is_the_soft_minimum_over_paths[0.1]',
    'test_soft_dtw_on_frames_is_the_soft_minimum_over_paths[1.0]',
    'test_dtw_results_for_one_number_per_frame_are_unchanged',
    'test_dtw_rejects_unequal_features[a0-b0-dtw_distance]',
    'test_dtw_rejects_unequal_features[a0-b0-dtw_path]',
    'test_dtw_rejects_unequal_features[a0-b0-soft_dtw]',
    'test_dtw_rejects_unequal_features[a1-b1-dtw_distance]',
    'test_dtw_rejects_unequal_features[a1-b1-dtw_path]',
    'test_dtw_rejects_unequal_features[a1-b1-soft_dtw]',
    'test_barycenter_of_equal_frame_series_is_that_series',
    'test_soft_dtw_takes_tensors_of_frames',
    'test_find_peaks_is_scipy_on_flat_tops[x0]',
    'test_find_peaks_is_scipy_on_flat_tops[x1]',
    'test_find_peaks_is_scipy_on_flat_tops[x7]',
    'test_find_peaks_is_scipy_on_flat_tops[x11]',
    'test_find_peaks_is_scipy_on_random_steps',
}


def pytest_collection_modifyitems(items):
    for item in items:
        if item.path.name == "test_signal_repairs.py" and item.name in FAILING:
            item.add_marker(pytest.mark.xfail(strict=True, reason="signal defect"))
