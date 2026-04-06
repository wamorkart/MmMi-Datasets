"""
Observable transforms: z -> x.

The paper (arXiv:2510.21686) uses invertible normalizing flows trained on
real data to map Gaussian latents to realistic observations. This module
provides:

  1. IdentityTransform       -- placeholder (z = x), useful for testing the MI framework
  2. TrainedFlowTransform    -- wraps a trained flow matching velocity model

For the HEP benchmark:
  - Flow 1 is trained on JetNet gluon jets (30 particles x 3 features = 90-dim)
  - Flow 2 is trained on CaloChallenge Dataset 1 photon showers (368-dim)

Since the flows are invertible, I(X1; X2) = I(Z1; Z2) by the data-processing equality.
"""

import numpy as np


class IdentityTransform:
    """Pass-through transform for testing. Trivially invertible."""

    def __init__(self, dim):
        self.dim = dim

    def forward(self, z):
        assert z.shape[1] == self.dim
        return z.copy()

    def inverse(self, x):
        assert x.shape[1] == self.dim
        return x.copy()


class TrainedFlowTransform:
    """
    Wraps a trained flow matching velocity model for use as a bijective transform.

    Uses ODE integration via the flow_matching library's ODESolver:
      forward(z):  z (Gaussian) -> x (data)   integrate t: 0 -> 1
      inverse(x):  x (data) -> z (Gaussian)   integrate t: 1 -> 0

    Parameters
    ----------
    velocity_model : VelocityMLP
        Trained velocity network v(x_t, t).
    dim : int
        Data dimensionality.
    step_size : float
        ODE solver step size.
    method : str
        ODE solver method (e.g., "midpoint", "euler").
    """

    def __init__(self, velocity_model, dim, step_size=0.01, method="midpoint"):
        import torch
        from flow_matching.solver.ode_solver import ODESolver
        from flow_matching.utils import ModelWrapper

        class _VelocityWrapper(ModelWrapper):
            def forward(self, x, t, **kwargs):
                t_batch = torch.zeros(x.shape[0], device=x.device) + t
                return self.model(x, t_batch)

        self.dim = dim
        self.step_size = step_size
        self.method = method
        self.device = next(velocity_model.parameters()).device
        velocity_model.eval()
        self.solver = ODESolver(velocity_model=_VelocityWrapper(velocity_model))

    def forward(self, z):
        """Map Gaussian latents to realistic observables (t: 0 -> 1)."""
        import torch

        with torch.no_grad():
            z_tensor = torch.tensor(z, dtype=torch.float32, device=self.device)
            time_grid = torch.tensor([0.0, 1.0], device=self.device)
            x_tensor = self.solver.sample(
                time_grid=time_grid,
                x_init=z_tensor,
                method=self.method,
                step_size=self.step_size,
                return_intermediates=False,
            )
            return x_tensor.cpu().numpy()

    def inverse(self, x):
        """Map observables back to Gaussian latents (t: 1 -> 0)."""
        import torch

        with torch.no_grad():
            x_tensor = torch.tensor(x, dtype=torch.float32, device=self.device)
            time_grid = torch.tensor([1.0, 0.0], device=self.device)
            z_tensor = self.solver.sample(
                time_grid=time_grid,
                x_init=x_tensor,
                method=self.method,
                step_size=self.step_size,
                return_intermediates=False,
            )
            return z_tensor.cpu().numpy()
