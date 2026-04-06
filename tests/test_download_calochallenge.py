"""
Tests for M-003: Download and explore CaloChallenge data.

Verifies that DownloadCaloChallenge law task:
  - Fetches photon HDF5 from Zenodo (10.5281/zenodo.8099322)
  - Produces (N, 368) voxel arrays plus (N, 1) incident energies
  - Contains 15 discrete energies from 256 MeV to 4 TeV
  - No NaN or Inf values
  - Total deposited energy vs incident energy correlation plotted
  - Layer-wise energy profiles are physically reasonable
"""

import os

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# CaloChallenge Dataset 1 layer structure (from binning_dataset_1_photons.xml)
# Relevant layers: 0, 1, 2, 3, 12 (other layers have 0 radial bins)
LAYER_IDS = [0, 1, 2, 3, 12]
LAYER_SIZES = [8, 160, 190, 5, 5]  # voxels per layer
LAYER_BOUNDARIES = [0, 8, 168, 358, 363, 368]  # cumulative start indices

# 15 discrete incident energies (in MeV): 256 MeV to 4 TeV, powers of 2
EXPECTED_ENERGIES_MEV = [256 * (2**i) for i in range(15)]
# That gives: 256, 512, 1024, ..., 4194304 MeV (= 4 TeV)

CALO_OUTPUT = os.environ.get("TEMPLATE_OUT", os.path.join(os.path.dirname(__file__), "..", "out"))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _find_calo_npz():
    """Find the DownloadCaloChallenge output .npz file."""
    for root, dirs, files in os.walk(CALO_OUTPUT):
        for f in files:
            if f == "calochallenge_photons.npz":
                return os.path.join(root, f)
    return None


@pytest.fixture(scope="module")
def calo_data():
    """Load the CaloChallenge data produced by the DownloadCaloChallenge task."""
    npz_path = _find_calo_npz()
    if npz_path is None:
        pytest.skip("DownloadCaloChallenge output not found — run the task first")
    return np.load(npz_path)


@pytest.fixture(scope="module")
def calo_npz_path():
    """Return path to the CaloChallenge .npz file."""
    path = _find_calo_npz()
    if path is None:
        pytest.skip("DownloadCaloChallenge output not found — run the task first")
    return path


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestDownloadCaloChallenge:
    """Tests for the DownloadCaloChallenge law task output."""

    def test_output_exists(self, calo_data):
        """The task must produce a .npz file."""
        assert calo_data is not None

    def test_showers_key_present(self, calo_data):
        """Output must contain a 'showers' array."""
        assert "showers" in calo_data

    def test_energies_key_present(self, calo_data):
        """Output must contain an 'incident_energies' or 'energies' array."""
        assert "energies" in calo_data

    def test_showers_shape_368_columns(self, calo_data):
        """Showers array must have 368 voxels (columns)."""
        showers = calo_data["showers"]
        assert showers.ndim == 2, f"Expected 2D array, got {showers.ndim}D"
        assert showers.shape[1] == 368, f"Expected 368 voxels, got {showers.shape[1]}"

    def test_energies_shape(self, calo_data):
        """Energies array must have shape (N, 1) matching number of showers."""
        showers = calo_data["showers"]
        energies = calo_data["energies"]
        assert (
            energies.shape[0] == showers.shape[0]
        ), f"Energy count {energies.shape[0]} != shower count {showers.shape[0]}"
        # energies can be (N,) or (N, 1)
        if energies.ndim == 2:
            assert energies.shape[1] == 1

    def test_no_nan_showers(self, calo_data):
        """No NaN values in shower data."""
        assert not np.any(np.isnan(calo_data["showers"])), "Found NaN in showers"

    def test_no_inf_showers(self, calo_data):
        """No Inf values in shower data."""
        assert not np.any(np.isinf(calo_data["showers"])), "Found Inf in showers"

    def test_no_nan_energies(self, calo_data):
        """No NaN values in incident energies."""
        assert not np.any(np.isnan(calo_data["energies"])), "Found NaN in energies"

    def test_showers_nonnegative(self, calo_data):
        """Calorimeter energy deposits must be non-negative."""
        showers = calo_data["showers"]
        assert np.all(showers >= 0), "Found negative energy deposits"

    def test_15_discrete_energies(self, calo_data):
        """Must contain exactly 15 discrete incident energy values."""
        energies = calo_data["energies"].ravel()
        unique_energies = np.unique(energies)
        assert (
            len(unique_energies) == 15
        ), f"Expected 15 discrete energies, got {len(unique_energies)}: {unique_energies}"

    def test_energy_range_256mev_to_4tev(self, calo_data):
        """Incident energies must span from 256 MeV to 4 TeV."""
        energies = calo_data["energies"].ravel()
        e_min = energies.min()
        e_max = energies.max()
        # Energies in MeV: 256 MeV to 4,194,304 MeV (4 TeV)
        # Allow for GeV units too: 0.256 GeV to 4096 GeV
        if e_max > 1e6:
            # Likely in MeV
            assert e_min < 300, f"Min energy {e_min} MeV too high (expected ~256 MeV)"
            assert e_max > 4e6, f"Max energy {e_max} MeV too low (expected ~4 TeV)"
        else:
            # Likely in GeV
            assert e_min < 0.3, f"Min energy {e_min} GeV too high (expected ~0.256 GeV)"
            assert e_max > 4000, f"Max energy {e_max} GeV too low (expected ~4096 GeV)"

    def test_deposited_vs_incident_energy_correlated(self, calo_data):
        """Total deposited energy should be positively correlated with incident energy."""
        showers = calo_data["showers"]
        energies = calo_data["energies"].ravel()
        total_deposited = showers.sum(axis=1)
        correlation = np.corrcoef(energies, total_deposited)[0, 1]
        assert (
            correlation > 0.8
        ), f"Deposited-vs-incident energy correlation = {correlation:.3f}, expected > 0.8"

    def test_layer_sizes_sum_to_368(self):
        """Verify our layer size constants are correct."""
        assert sum(LAYER_SIZES) == 368

    def test_layer_energy_profiles_reasonable(self, calo_data):
        """
        Layer-wise mean energy should be physically reasonable:
        middle layers (1, 2) should contain more energy than edge layers.
        """
        showers = calo_data["showers"]
        layer_means = []
        for i, (start, end) in enumerate(zip(LAYER_BOUNDARIES[:-1], LAYER_BOUNDARIES[1:])):
            layer_energy = showers[:, start:end].sum(axis=1).mean()
            layer_means.append(layer_energy)

        # Layers 1 and 2 (main EM shower layers) should have more energy
        # than the presampler (layer 0) and back layers (3, 4)
        main_energy = layer_means[1] + layer_means[2]
        edge_energy = layer_means[0] + layer_means[3] + layer_means[4]
        assert main_energy > edge_energy, (
            f"Main layers energy ({main_energy:.1f}) should exceed "
            f"edge layers ({edge_energy:.1f})"
        )

    def test_deposited_energy_plot_exists(self, calo_npz_path):
        """Total deposited energy vs incident energy plot must exist."""
        plot_dir = os.path.join(os.path.dirname(calo_npz_path), "plots")
        plot_path = os.path.join(plot_dir, "deposited_vs_incident_energy.pdf")
        assert os.path.exists(plot_path), f"Missing plot: {plot_path}"

    def test_layer_energy_profile_plot_exists(self, calo_npz_path):
        """Layer-wise energy profile plot must exist."""
        plot_dir = os.path.join(os.path.dirname(calo_npz_path), "plots")
        plot_path = os.path.join(plot_dir, "layer_energy_profiles.pdf")
        assert os.path.exists(plot_path), f"Missing plot: {plot_path}"
