"""
Tests for M-005: Train normalizing flow on JetNet (tracker) via flow matching.

Tests cover:
  - VelocityMLP construction and forward pass
  - Flow matching training loop (tiny data, few epochs)
  - NLL/loss convergence and val stability
  - Generated sample shape and validity
  - ODE round-trip (forward + inverse) on a tiny model
"""

import json
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


# ---------------------------------------------------------------------------
# Unit tests: VelocityMLP
# ---------------------------------------------------------------------------


class TestVelocityMLP:
    def test_output_shape(self):
        from benchmark.velocity_net import VelocityMLP

        model = VelocityMLP(data_dim=90, hidden_dim=64, n_blocks=2)
        x = torch.randn(8, 90)
        t = torch.rand(8)
        out = model(x, t)
        assert out.shape == (8, 90)

    def test_output_shape_calo(self):
        from benchmark.velocity_net import VelocityMLP

        model = VelocityMLP(data_dim=368, hidden_dim=64, n_blocks=2)
        x = torch.randn(4, 368)
        t = torch.rand(4)
        out = model(x, t)
        assert out.shape == (4, 368)

    def test_no_nan_output(self):
        from benchmark.velocity_net import VelocityMLP

        model = VelocityMLP(data_dim=90, hidden_dim=64, n_blocks=3)
        x = torch.randn(16, 90)
        t = torch.rand(16)
        out = model(x, t)
        assert not torch.isnan(out).any()
        assert not torch.isinf(out).any()

    def test_different_times_give_different_output(self):
        from benchmark.velocity_net import VelocityMLP

        model = VelocityMLP(data_dim=10, hidden_dim=32, n_blocks=2)
        x = torch.randn(4, 10)
        out_t0 = model(x, torch.zeros(4))
        out_t1 = model(x, torch.ones(4))
        assert not torch.allclose(out_t0, out_t1, atol=1e-5)

    def test_gradient_flows(self):
        from benchmark.velocity_net import VelocityMLP

        model = VelocityMLP(data_dim=10, hidden_dim=32, n_blocks=2)
        x = torch.randn(4, 10, requires_grad=True)
        t = torch.rand(4)
        out = model(x, t)
        loss = out.sum()
        loss.backward()
        assert x.grad is not None
        assert x.grad.shape == (4, 10)


# ---------------------------------------------------------------------------
# Unit tests: flow matching training step
# ---------------------------------------------------------------------------


class TestFlowMatchingTraining:
    def test_loss_decreases(self):
        """A few training steps should reduce the loss on small data."""
        from flow_matching.path import CondOTProbPath

        from benchmark.velocity_net import VelocityMLP

        dim = 10
        model = VelocityMLP(data_dim=dim, hidden_dim=32, n_blocks=2)
        path = CondOTProbPath()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        # Create simple training data (mixture of 2 Gaussians)
        data = torch.cat([torch.randn(50, dim) + 2, torch.randn(50, dim) - 2])

        losses = []
        for _ in range(30):
            x_1 = data[torch.randint(len(data), (32,))]
            x_0 = torch.randn_like(x_1)
            t = torch.rand(x_1.shape[0])
            path_sample = path.sample(t=t, x_0=x_0, x_1=x_1)
            pred = model(path_sample.x_t, t)
            loss = torch.pow(pred - path_sample.dx_t, 2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        # Loss should decrease overall
        assert losses[-1] < losses[0], f"Loss didn't decrease: {losses[0]:.4f} -> {losses[-1]:.4f}"

    def test_cond_ot_path_interpolation(self):
        """Verify CondOTProbPath produces correct linear interpolation."""
        from flow_matching.path import CondOTProbPath

        path = CondOTProbPath()
        x_0 = torch.zeros(5, 3)
        x_1 = torch.ones(5, 3)
        t = torch.tensor([0.5] * 5)
        sample = path.sample(t=t, x_0=x_0, x_1=x_1)
        # At t=0.5, x_t should be ~0.5 (midpoint of linear interpolation)
        assert torch.allclose(sample.x_t, torch.full((5, 3), 0.5), atol=0.01)
        # Velocity should be x_1 - x_0 = 1.0
        assert torch.allclose(sample.dx_t, torch.ones(5, 3), atol=0.01)


# ---------------------------------------------------------------------------
# Unit tests: ODE solver sampling and round-trip
# ---------------------------------------------------------------------------


class TestODESolver:
    def _make_trained_model(self, dim=10, n_steps=100):
        """Train a tiny model for a few steps and return it."""
        from flow_matching.path import CondOTProbPath

        from benchmark.velocity_net import VelocityMLP

        model = VelocityMLP(data_dim=dim, hidden_dim=64, n_blocks=2)
        path = CondOTProbPath()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        data = torch.randn(200, dim) * 0.5 + 1.0  # shifted Gaussian

        for _ in range(n_steps):
            x_1 = data[torch.randint(len(data), (64,))]
            x_0 = torch.randn_like(x_1)
            t = torch.rand(x_1.shape[0])
            ps = path.sample(t=t, x_0=x_0, x_1=x_1)
            loss = torch.pow(model(ps.x_t, t) - ps.dx_t, 2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()
        return model

    def test_sample_shape(self):
        """ODESolver should produce samples with correct shape."""
        from flow_matching.solver.ode_solver import ODESolver
        from flow_matching.utils import ModelWrapper

        class Wrapper(ModelWrapper):
            def forward(self, x, t, **kwargs):
                t_batch = torch.zeros(x.shape[0], device=x.device) + t
                return self.model(x, t_batch)

        model = self._make_trained_model(dim=10)
        solver = ODESolver(velocity_model=Wrapper(model))
        x_0 = torch.randn(20, 10)
        time_grid = torch.tensor([0.0, 1.0])

        with torch.no_grad():
            samples = solver.sample(
                time_grid=time_grid,
                x_init=x_0,
                method="midpoint",
                step_size=0.05,
                return_intermediates=False,
            )
        assert samples.shape == (20, 10)
        assert not torch.isnan(samples).any()

    def test_round_trip_low_dim(self):
        """Forward then inverse should approximately recover the input."""
        from benchmark.transforms import TrainedFlowTransform

        dim = 10
        model = self._make_trained_model(dim=dim, n_steps=200)
        transform = TrainedFlowTransform(model, dim=dim, step_size=0.02, method="midpoint")

        z = np.random.randn(50, dim).astype(np.float32)
        x = transform.forward(z)
        z_recovered = transform.inverse(x)
        rmse = np.sqrt(np.mean((z - z_recovered) ** 2))
        # ODE round-trip should be reasonably accurate
        assert rmse < 0.5, f"Round-trip RMSE too high: {rmse:.4f}"


# ---------------------------------------------------------------------------
# Integration tests: TrainFlow output artifacts
# ---------------------------------------------------------------------------

OUT_DIR = os.environ.get("TEMPLATE_OUT", os.path.join(os.path.dirname(__file__), "..", "out"))
FLOW_DIR = os.path.join(OUT_DIR, "version_dev", "TrainFlow")


def _flow_outputs_exist():
    model_path = os.path.join(FLOW_DIR, "flow_tracker.pt")
    history_path = os.path.join(FLOW_DIR, "history_tracker.json")
    return os.path.exists(model_path) and os.path.exists(history_path)


@pytest.mark.skipif(not _flow_outputs_exist(), reason="TrainFlow tracker not yet run")
class TestTrainFlowTrackerOutputs:
    """Integration tests that check artifacts from a completed TrainFlow run."""

    @pytest.fixture(autouse=True)
    def load_artifacts(self):
        self.model_path = os.path.join(FLOW_DIR, "flow_tracker.pt")
        self.history_path = os.path.join(FLOW_DIR, "history_tracker.json")
        with open(self.history_path) as f:
            self.history = json.load(f)
        self.ckpt = torch.load(self.model_path, map_location="cpu", weights_only=True)

    def test_checkpoint_keys(self):
        expected = {"state_dict", "dim", "hidden_dim", "n_blocks", "modality"}
        assert expected.issubset(set(self.ckpt.keys()))

    def test_dim_is_90(self):
        assert self.ckpt["dim"] == 90

    def test_history_has_train_and_val(self):
        assert "train_loss" in self.history
        assert "val_loss" in self.history
        assert len(self.history["train_loss"]) > 0
        assert len(self.history["val_loss"]) > 0

    def test_train_loss_decreases(self):
        losses = self.history["train_loss"]
        first_5 = np.mean(losses[:5])
        last_5 = np.mean(losses[-5:])
        assert last_5 < first_5, f"Train loss didn't decrease: {first_5:.4f} -> {last_5:.4f}"

    def test_val_loss_stable_last_10(self):
        """Val loss should be relatively stable in the last 10 epochs."""
        val = self.history["val_loss"]
        last_10 = val[-10:]
        std = np.std(last_10)
        mean = np.mean(last_10)
        cv = std / mean if mean > 0 else 0
        assert cv < 0.3, f"Val loss unstable in last 10 epochs: CV={cv:.3f}"

    def test_val_loss_not_diverging(self):
        """Val loss at end should not be much worse than best."""
        val = self.history["val_loss"]
        best = min(val)
        last = val[-1]
        assert last < 2.0 * best, f"Val loss diverged: best={best:.4f}, last={last:.4f}"

    def test_generated_samples_exist(self):
        gen_path = os.path.join(FLOW_DIR, "generated_tracker.npz")
        assert os.path.exists(gen_path)
        gen = np.load(gen_path)
        assert "generated" in gen
        assert gen["generated"].shape[1] == 90

    def test_generated_samples_no_nan(self):
        gen_path = os.path.join(FLOW_DIR, "generated_tracker.npz")
        gen = np.load(gen_path)
        assert not np.any(np.isnan(gen["generated"]))
        assert not np.any(np.isinf(gen["generated"]))

    def test_comparison_plots_exist(self):
        plot_dir = os.path.join(FLOW_DIR, "plots")
        for name in ["compare_eta_rel.pdf", "compare_phi_rel.pdf", "compare_pt_rel.pdf"]:
            assert os.path.exists(os.path.join(plot_dir, name)), f"Missing plot: {name}"

    def test_model_loads_and_generates(self):
        """Load the saved model and verify it can generate samples."""
        from benchmark.velocity_net import VelocityMLP

        model = VelocityMLP(
            data_dim=self.ckpt["dim"],
            hidden_dim=self.ckpt["hidden_dim"],
            n_blocks=self.ckpt["n_blocks"],
        )
        model.load_state_dict(self.ckpt["state_dict"])
        model.eval()

        x = torch.randn(5, 90)
        t = torch.rand(5)
        with torch.no_grad():
            v = model(x, t)
        assert v.shape == (5, 90)
        assert not torch.isnan(v).any()
