"""
Tests for M-002: Download and explore JetNet data.

Verifies that DownloadJetNet law task:
  - Fetches gluon jets via jetnet package
  - Produces (N, 30, 3) arrays flattened to (N, 90)
  - Downloads at least 50k jets
  - Contains no NaN or Inf values
  - Produces marginal distribution plots for eta_rel, phi_rel, pT_rel
"""

import os

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

JETNET_OUTPUT = os.environ.get("TEMPLATE_OUT", os.path.join(os.path.dirname(__file__), "..", "out"))


def _find_jetnet_npz():
    """Find the DownloadJetNet output .npz file."""
    search_dir = JETNET_OUTPUT
    for root, dirs, files in os.walk(search_dir):
        for f in files:
            if f.startswith("jetnet_g_") and f.endswith(".npz"):
                return os.path.join(root, f)
    return None


@pytest.fixture(scope="module")
def jetnet_data():
    """Load the JetNet data produced by the DownloadJetNet task."""
    npz_path = _find_jetnet_npz()
    if npz_path is None:
        pytest.skip("DownloadJetNet output not found — run the task first")
    return np.load(npz_path)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestDownloadJetNet:
    """Tests for the DownloadJetNet law task output."""

    def test_output_exists(self, jetnet_data):
        """The task must produce a .npz file."""
        assert jetnet_data is not None

    def test_particles_key_present(self, jetnet_data):
        """Output must contain a 'particles' array."""
        assert "particles" in jetnet_data

    def test_at_least_50k_jets(self, jetnet_data):
        """Must download at least 50,000 jets."""
        particles = jetnet_data["particles"]
        assert particles.shape[0] >= 50000, f"Expected >= 50000 jets, got {particles.shape[0]}"

    def test_flattened_shape_divisible_by_90(self, jetnet_data):
        """
        Particles should be flattened to (N, 90):
        30 particles x 3 features (eta_rel, phi_rel, pt_rel).
        """
        particles = jetnet_data["particles"]
        assert particles.ndim == 2, f"Expected 2D array, got {particles.ndim}D"
        assert particles.shape[1] == 90, f"Expected 90 features (30*3), got {particles.shape[1]}"

    def test_can_reshape_to_30x3(self, jetnet_data):
        """Flattened data must be reshapeable to (N, 30, 3)."""
        particles = jetnet_data["particles"]
        reshaped = particles.reshape(-1, 30, 3)
        assert reshaped.shape == (particles.shape[0], 30, 3)

    def test_no_nan(self, jetnet_data):
        """No NaN values in particle data."""
        particles = jetnet_data["particles"]
        assert not np.any(np.isnan(particles)), "Found NaN values in jet data"

    def test_no_inf(self, jetnet_data):
        """No Inf values in particle data."""
        particles = jetnet_data["particles"]
        assert not np.any(np.isinf(particles)), "Found Inf values in jet data"

    def test_jet_features_present(self, jetnet_data):
        """Output should contain jet-level features."""
        assert "jet_features" in jetnet_data

    def test_marginal_plots_exist(self, jetnet_data):
        """
        Marginal distribution plots for eta_rel, phi_rel, pT_rel must be
        generated alongside the data.
        """
        npz_path = _find_jetnet_npz()
        plot_dir = os.path.join(os.path.dirname(npz_path), "plots")
        expected_plots = [
            "marginal_eta_rel.pdf",
            "marginal_phi_rel.pdf",
            "marginal_pt_rel.pdf",
        ]
        for plot_name in expected_plots:
            plot_path = os.path.join(plot_dir, plot_name)
            assert os.path.exists(plot_path), f"Missing plot: {plot_path}"

    def test_eta_rel_range_physical(self, jetnet_data):
        """eta_rel values should be in a physically reasonable range."""
        particles = jetnet_data["particles"].reshape(-1, 30, 3)
        eta_rel = particles[:, :, 0]
        # Non-zero particles only (zero-padded particles have all zeros)
        mask = np.any(particles != 0, axis=-1)
        eta_active = eta_rel[mask]
        assert (
            np.abs(eta_active).max() < 2.0
        ), f"eta_rel max abs = {np.abs(eta_active).max():.3f}, expected < 2.0"

    def test_phi_rel_range_physical(self, jetnet_data):
        """phi_rel values should be in a physically reasonable range."""
        particles = jetnet_data["particles"].reshape(-1, 30, 3)
        phi_rel = particles[:, :, 1]
        mask = np.any(particles != 0, axis=-1)
        phi_active = phi_rel[mask]
        assert (
            np.abs(phi_active).max() < 2.0
        ), f"phi_rel max abs = {np.abs(phi_active).max():.3f}, expected < 2.0"

    def test_pt_rel_nonnegative(self, jetnet_data):
        """pT_rel values should be non-negative (relative transverse momentum)."""
        particles = jetnet_data["particles"].reshape(-1, 30, 3)
        pt_rel = particles[:, :, 2]
        assert np.all(pt_rel >= 0), "Found negative pT_rel values"
