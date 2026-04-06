"""
Tests for M-004: Preprocess and standardize both modalities.

Verifies that PreprocessData law task:
  - JetNet features standardized to zero mean / unit variance with zero-padded particles handled
  - CaloChallenge voxels log1p-transformed then standardized
  - Preprocessing parameters (mean, std) saved for inverse transforms
  - Preprocessed features have mean within 0.01 of 0 and std within 0.01 of 1
  - Inverse preprocessing recovers original data to float32 precision
"""

import os

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

TEMPLATE_OUT = os.environ.get("TEMPLATE_OUT", os.path.join(os.path.dirname(__file__), "..", "out"))


def _find_preprocess_npz(modality):
    """Find the PreprocessData output .npz file for a given modality."""
    for root, dirs, files in os.walk(TEMPLATE_OUT):
        for f in files:
            if f == f"preprocessed_{modality}.npz":
                return os.path.join(root, f)
    return None


@pytest.fixture(scope="module")
def tracker_data():
    """Load preprocessed tracker (JetNet) data."""
    npz_path = _find_preprocess_npz("tracker")
    if npz_path is None:
        pytest.skip("PreprocessData(modality=tracker) output not found — run the task first")
    return np.load(npz_path)


@pytest.fixture(scope="module")
def calo_data():
    """Load preprocessed calorimeter (CaloChallenge) data."""
    npz_path = _find_preprocess_npz("calo")
    if npz_path is None:
        pytest.skip("PreprocessData(modality=calo) output not found — run the task first")
    return np.load(npz_path)


# ---------------------------------------------------------------------------
# Tracker (JetNet) preprocessing tests
# ---------------------------------------------------------------------------


class TestPreprocessTracker:
    """Tests for JetNet preprocessing."""

    def test_output_exists(self, tracker_data):
        """PreprocessData(modality=tracker) must produce output."""
        assert tracker_data is not None

    def test_data_key_present(self, tracker_data):
        """Output must contain 'data' array (preprocessed features)."""
        assert "data" in tracker_data

    def test_mean_key_present(self, tracker_data):
        """Output must contain 'mean' array for inverse transform."""
        assert "mean" in tracker_data

    def test_std_key_present(self, tracker_data):
        """Output must contain 'std' array for inverse transform."""
        assert "std" in tracker_data

    def test_shape_preserved(self, tracker_data):
        """Preprocessed data must have same shape as input (N, 90)."""
        data = tracker_data["data"]
        assert data.ndim == 2
        assert data.shape[1] == 90, f"Expected 90 features, got {data.shape[1]}"

    def test_no_nan(self, tracker_data):
        """No NaN values in preprocessed data."""
        assert not np.any(np.isnan(tracker_data["data"])), "Found NaN in preprocessed tracker data"

    def test_no_inf(self, tracker_data):
        """No Inf values in preprocessed data."""
        assert not np.any(np.isinf(tracker_data["data"])), "Found Inf in preprocessed tracker data"

    def test_nonzero_mean_near_zero(self, tracker_data):
        """
        Non-zero entries (active particles) should have mean within 0.01 of 0
        after standardization.
        """
        data = tracker_data["data"]
        # Reshape to (N, 30, 3) to identify zero-padded particles
        reshaped = data.reshape(-1, 30, 3)
        mask = tracker_data["mask"] if "mask" in tracker_data else np.any(reshaped != 0, axis=-1)
        for feat_idx in range(3):
            feat_vals = reshaped[:, :, feat_idx][mask]
            feat_mean = np.abs(feat_vals.mean())
            assert feat_mean < 0.01, f"Feature {feat_idx} mean = {feat_mean:.4f}, expected < 0.01"

    def test_nonzero_std_near_one(self, tracker_data):
        """
        Non-zero entries (active particles) should have std within 0.01 of 1
        after standardization.
        """
        data = tracker_data["data"]
        reshaped = data.reshape(-1, 30, 3)
        mask = tracker_data["mask"] if "mask" in tracker_data else np.any(reshaped != 0, axis=-1)
        for feat_idx in range(3):
            feat_vals = reshaped[:, :, feat_idx][mask]
            feat_std = feat_vals.std()
            assert (
                abs(feat_std - 1.0) < 0.01
            ), f"Feature {feat_idx} std = {feat_std:.4f}, expected within 0.01 of 1.0"

    def test_zero_padded_remain_zero(self, tracker_data):
        """Zero-padded particles should remain zero after preprocessing."""
        data = tracker_data["data"]
        reshaped = data.reshape(-1, 30, 3)
        mask = tracker_data["mask"] if "mask" in tracker_data else np.any(reshaped != 0, axis=-1)
        # Entries where mask is False should be zero
        zero_entries = reshaped[~mask]
        assert np.allclose(zero_entries, 0.0), "Zero-padded particles should remain zero"

    def test_inverse_recovers_original(self, tracker_data):
        """Inverse preprocessing must recover original data to float32 precision."""
        data = tracker_data["data"]
        mean = tracker_data["mean"]
        std = tracker_data["std"]
        original = tracker_data["original"]

        # Inverse: x_original = x_preprocessed * std + mean
        # But zero-padded entries were kept at zero, so apply inverse only to non-zero
        reshaped = data.reshape(-1, 30, 3)
        mask = tracker_data["mask"] if "mask" in tracker_data else np.any(reshaped != 0, axis=-1)

        recovered = data * std + mean
        recovered_reshaped = recovered.reshape(-1, 30, 3)
        # Re-zero the padded entries
        recovered_reshaped[~mask] = 0.0
        recovered_flat = recovered_reshaped.reshape(-1, 90)

        np.testing.assert_allclose(
            recovered_flat,
            original,
            atol=1e-5,
            rtol=1e-5,
            err_msg="Inverse preprocessing failed to recover original JetNet data",
        )

    def test_params_shape(self, tracker_data):
        """Mean and std arrays must have shape (90,)."""
        assert tracker_data["mean"].shape == (90,), f"mean shape {tracker_data['mean'].shape}"
        assert tracker_data["std"].shape == (90,), f"std shape {tracker_data['std'].shape}"


# ---------------------------------------------------------------------------
# Calorimeter (CaloChallenge) preprocessing tests
# ---------------------------------------------------------------------------


class TestPreprocessCalo:
    """Tests for CaloChallenge preprocessing."""

    def test_output_exists(self, calo_data):
        """PreprocessData(modality=calo) must produce output."""
        assert calo_data is not None

    def test_data_key_present(self, calo_data):
        """Output must contain 'data' array (preprocessed features)."""
        assert "data" in calo_data

    def test_mean_key_present(self, calo_data):
        """Output must contain 'mean' array for inverse transform."""
        assert "mean" in calo_data

    def test_std_key_present(self, calo_data):
        """Output must contain 'std' array for inverse transform."""
        assert "std" in calo_data

    def test_shape_preserved(self, calo_data):
        """Preprocessed data must have same shape as input (N, 368)."""
        data = calo_data["data"]
        assert data.ndim == 2
        assert data.shape[1] == 368, f"Expected 368 features, got {data.shape[1]}"

    def test_no_nan(self, calo_data):
        """No NaN values in preprocessed data."""
        assert not np.any(np.isnan(calo_data["data"])), "Found NaN in preprocessed calo data"

    def test_no_inf(self, calo_data):
        """No Inf values in preprocessed data."""
        assert not np.any(np.isinf(calo_data["data"])), "Found Inf in preprocessed calo data"

    def test_mean_near_zero(self, calo_data):
        """Preprocessed features should have mean within 0.01 of 0."""
        data = calo_data["data"]
        col_means = data.mean(axis=0)
        max_abs_mean = np.abs(col_means).max()
        assert (
            max_abs_mean < 0.01
        ), f"Max absolute column mean = {max_abs_mean:.4f}, expected < 0.01"

    def test_std_near_one(self, calo_data):
        """Preprocessed features should have std within 0.01 of 1."""
        data = calo_data["data"]
        col_stds = data.std(axis=0)
        max_std_dev = np.abs(col_stds - 1.0).max()
        assert max_std_dev < 0.01, f"Max |std - 1| = {max_std_dev:.4f}, expected < 0.01"

    def test_inverse_recovers_original(self, calo_data):
        """Inverse preprocessing (unstandardize then expm1) must recover original data."""
        data = calo_data["data"]
        mean = calo_data["mean"]
        std = calo_data["std"]
        original = calo_data["original"]

        # Inverse: x_log = x_preprocessed * std + mean, then x = expm1(x_log)
        recovered_log = data * std + mean
        recovered = np.expm1(recovered_log)

        np.testing.assert_allclose(
            recovered,
            original,
            atol=1e-2,
            rtol=1e-5,
            err_msg="Inverse preprocessing failed to recover original CaloChallenge data",
        )

    def test_params_shape(self, calo_data):
        """Mean and std arrays must have shape (368,)."""
        assert calo_data["mean"].shape == (368,), f"mean shape {calo_data['mean'].shape}"
        assert calo_data["std"].shape == (368,), f"std shape {calo_data['std'].shape}"

    def test_log1p_applied(self, calo_data):
        """
        Verify log1p was applied: the unstandardized data should match
        log1p of the original.
        """
        data = calo_data["data"]
        mean = calo_data["mean"]
        std = calo_data["std"]
        original = calo_data["original"]

        unstandardized = data * std + mean
        expected_log = np.log1p(original)

        np.testing.assert_allclose(
            unstandardized,
            expected_log,
            atol=1e-5,
            rtol=1e-5,
            err_msg="Unstandardized data does not match log1p(original)",
        )
