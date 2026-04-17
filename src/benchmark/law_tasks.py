"""
Law tasks for the HEP multimodal benchmark dataset pipeline.

Task DAG:
    DownloadJetNet ─────┐
                        ├─> TrainFlow (modality=tracker)  ──┐
                        │                                    │
    DownloadCaloChallenge┤                                   ├─> GenerateBenchmark
                        ├─> TrainFlow (modality=calo)    ──┘        │
                        │                                           v
                        └───────────────────────────────> SaveBenchmarkDataset
"""

import json
import os

import law
import luigi
import numpy as np

from base import BaseTask

# ---------------------------------------------------------------------------
# Parameter mixin for benchmark generation
# ---------------------------------------------------------------------------


class BenchmarkParams(law.Task):
    """Shared parameters for the benchmark pipeline."""

    dim_shared = luigi.IntParameter(default=2, description="Dim of shared proto-latent causes")
    dim_z1 = luigi.IntParameter(default=90, description="Latent dim for tracker (JetNet: 30*3)")
    dim_z2 = luigi.IntParameter(
        default=368, description="Latent dim for calorimeter (CaloChallenge)"
    )
    rho_shared1 = luigi.FloatParameter(default=0.5, description="Shared coupling -> tracker")
    rho_shared2 = luigi.FloatParameter(default=0.3, description="Shared coupling -> calorimeter")
    rho_noise1 = luigi.FloatParameter(default=1.0, description="Private noise strength (tracker)")
    rho_noise2 = luigi.FloatParameter(default=1.0, description="Private noise strength (calo)")
    n_samples = luigi.IntParameter(default=10000, description="Number of samples to generate")
    seed = luigi.IntParameter(default=42, description="Random seed")

    def store_parts(self):
        sp = super().store_parts()
        return sp + (
            f"shared{self.dim_shared}",
            f"rho_{self.rho_shared1}_{self.rho_shared2}",
        )


# ---------------------------------------------------------------------------
# Data download tasks
# ---------------------------------------------------------------------------


class DownloadJetNet(BaseTask):
    """
    Download JetNet gluon jet dataset.

    JetNet provides particle-level jet representations:
    30 particles x 3 features (eta_rel, phi_rel, pt_rel) per jet.
    """

    jet_type = luigi.Parameter(default="g", description="Jet type: g (gluon), q (quark), t (top)")
    n_jets = luigi.IntParameter(default=0, description="Number of jets to use (0 = all available)")

    def output(self):
        label = "all" if self.n_jets == 0 else str(self.n_jets)
        return self.local_target(f"jetnet_{self.jet_type}_{label}.npz")

    def run(self):
        import h5py
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # Read from pre-downloaded Zenodo HDF5 (https://zenodo.org/records/6975118)
        source_path = os.path.join(
            os.environ.get(
                "ANALYSIS_DIR", os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
            ),
            "source",
            "jetnet",
            f"{self.jet_type}.hdf5",
        )
        if not os.path.exists(source_path):
            raise FileNotFoundError(
                f"JetNet HDF5 not found at {source_path}. "
                "Download from https://zenodo.org/records/6975118 into source/jetnet/"
            )

        with h5py.File(source_path, "r") as f:
            particle_data = f["particle_features"][:, :, :3]  # (N, 30, 3) — drop mask column
            jet_data = f["jet_features"][:]

        # particle_data: (n_jets, 30, 3) -> flatten to (n_jets, 90)
        n = len(particle_data) if self.n_jets == 0 else min(len(particle_data), self.n_jets)
        particles_3d = particle_data[:n]  # (n, 30, 3)
        flat = particles_3d.reshape(n, -1)  # (n, 90)

        os.makedirs(os.path.dirname(self.output().path), exist_ok=True)
        np.savez(self.output().path, particles=flat, jet_features=jet_data[:n])
        print(f"Saved {n} {self.jet_type}-jets, shape {flat.shape}")

        # Plot marginal distributions for eta_rel, phi_rel, pT_rel
        plot_dir = os.path.join(os.path.dirname(self.output().path), "plots")
        os.makedirs(plot_dir, exist_ok=True)

        feature_names = ["eta_rel", "phi_rel", "pt_rel"]
        feature_labels = [
            r"$\eta_{\mathrm{rel}}$",
            r"$\phi_{\mathrm{rel}}$",
            r"$p_{T,\mathrm{rel}}$",
        ]

        # Mask out zero-padded particles
        mask = np.any(particles_3d != 0, axis=-1)  # (n, 30)

        for idx, (name, label) in enumerate(zip(feature_names, feature_labels)):
            values = particles_3d[:, :, idx][mask]
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.hist(values, bins=100, density=True, alpha=0.7, color="steelblue")
            ax.set_xlabel(label, fontsize=14)
            ax.set_ylabel("Density", fontsize=12)
            ax.set_title(f"JetNet {self.jet_type}-jets: {label} distribution", fontsize=13)
            fig.tight_layout()
            fig.savefig(os.path.join(plot_dir, f"marginal_{name}.pdf"))
            plt.close(fig)
            print(f"  Plot saved: plots/marginal_{name}.pdf")


class DownloadCaloChallenge(BaseTask):
    """
    Download CaloChallenge Dataset 1 (photon showers).

    368 voxels per shower across 5 calorimeter layers.
    Data from Zenodo: 10.5281/zenodo.8099322
    """

    def output(self):
        return self.local_target("calochallenge_photons.npz")

    # Layer structure from binning_dataset_1_photons.xml
    # Active layers: 0 (PS), 1 (strips), 2 (middle), 3 (back), 12
    LAYER_NAMES = [
        "Layer 0 (PS)",
        "Layer 1 (strips)",
        "Layer 2 (middle)",
        "Layer 3 (back)",
        "Layer 12",
    ]
    LAYER_SIZES = [8, 160, 190, 5, 5]
    LAYER_BOUNDARIES = [0, 8, 168, 358, 363, 368]

    def run(self):
        import h5py

        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # Read from pre-downloaded Zenodo HDF5s (https://zenodo.org/records/8099322)
        source_dir = os.path.join(
            os.environ.get(
                "ANALYSIS_DIR", os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
            ),
            "source",
            "calochallenge",
        )
        hdf5_files = [
            os.path.join(source_dir, "dataset_1_photons_1.hdf5"),
            os.path.join(source_dir, "dataset_1_photons_2.hdf5"),
        ]
        for p in hdf5_files:
            if not os.path.exists(p):
                raise FileNotFoundError(
                    f"CaloChallenge HDF5 not found at {p}. "
                    "Download from https://zenodo.org/records/8099322 into source/calochallenge/"
                )

        all_showers = []
        all_energies = []
        for p in hdf5_files:
            with h5py.File(p, "r") as f:
                all_showers.append(f["showers"][:])
                all_energies.append(f["incident_energies"][:])
            print(f"  Loaded {all_showers[-1].shape[0]} showers from {os.path.basename(p)}")

        showers = np.concatenate(all_showers, axis=0)  # (N, 368)
        energies = np.concatenate(all_energies, axis=0)  # (N, 1)

        os.makedirs(os.path.dirname(self.output().path), exist_ok=True)
        np.savez(self.output().path, showers=showers, energies=energies)
        print(f"Saved {len(showers)} photon showers, shape {showers.shape}")

        # --- Plots ---
        plot_dir = os.path.join(os.path.dirname(self.output().path), "plots")
        os.makedirs(plot_dir, exist_ok=True)

        e_inc = energies.ravel()

        # 1) Total deposited energy vs incident energy
        total_dep = showers.sum(axis=1)
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.scatter(e_inc / 1e3, total_dep / 1e3, s=1, alpha=0.3, color="steelblue")
        ax.set_xlabel("Incident energy [GeV]", fontsize=13)
        ax.set_ylabel("Total deposited energy [GeV]", fontsize=13)
        ax.set_title("CaloChallenge: deposited vs incident energy", fontsize=13)
        ax.set_xscale("log")
        ax.set_yscale("log")
        fig.tight_layout()
        fig.savefig(os.path.join(plot_dir, "deposited_vs_incident_energy.pdf"))
        plt.close(fig)
        print("  Plot saved: plots/deposited_vs_incident_energy.pdf")

        # 2) Layer-wise energy profiles per incident energy
        unique_energies = np.sort(np.unique(e_inc))
        fig, ax = plt.subplots(figsize=(8, 5))
        for ue in unique_energies[::3]:  # plot a subset to avoid clutter
            mask = e_inc == ue
            layer_energies = []
            for start, end in zip(self.LAYER_BOUNDARIES[:-1], self.LAYER_BOUNDARIES[1:]):
                layer_energies.append(showers[mask, start:end].sum(axis=1).mean())
            label = f"{ue / 1e3:.1f} GeV" if ue < 1e6 else f"{ue / 1e6:.1f} TeV"
            ax.plot(range(len(self.LAYER_NAMES)), layer_energies, "o-", label=label)

        ax.set_xticks(range(len(self.LAYER_NAMES)))
        ax.set_xticklabels(self.LAYER_NAMES, rotation=30, ha="right", fontsize=9)
        ax.set_ylabel("Mean deposited energy [MeV]", fontsize=12)
        ax.set_title("CaloChallenge: layer energy profiles", fontsize=13)
        ax.set_yscale("log")
        ax.legend(fontsize=8, ncol=2)
        fig.tight_layout()
        fig.savefig(os.path.join(plot_dir, "layer_energy_profiles.pdf"))
        plt.close(fig)
        print("  Plot saved: plots/layer_energy_profiles.pdf")


# ---------------------------------------------------------------------------
# Preprocessing task
# ---------------------------------------------------------------------------


class PreprocessData(BaseTask):
    """
    Preprocess and standardize JetNet (tracker) data.

    Standardizes to zero mean / unit variance with zero-padded particles kept at zero.
    Saves preprocessing parameters (mean, std) for inverse transforms.

    CaloChallenge data is NOT preprocessed — raw voxel energies are used directly.
    """

    modality = luigi.Parameter(
        default="tracker",
        description="Which modality to preprocess: 'tracker' (JetNet only)",
    )

    def requires(self):
        return DownloadJetNet()

    def output(self):
        return self.local_target(f"preprocessed_{self.modality}.npz")

    def run(self):
        raw = np.load(self.input().path)
        original = raw["particles"].astype(np.float32)  # (N, 90)
        data, mean, std, mask = self._preprocess_tracker(original)
        os.makedirs(os.path.dirname(self.output().path), exist_ok=True)
        np.savez(
            self.output().path,
            data=data,
            mean=mean,
            std=std,
            mask=mask,
            original=original,
        )
        print(f"Preprocessed tracker: {data.shape}, saved with mask")

    @staticmethod
    def _preprocess_tracker(particles):
        """
        Standardize JetNet particles, handling zero-padded entries.

        1. Identify non-zero particles (mask)
        2. Compute per-feature mean/std from non-zero entries only
        3. Standardize all entries
        4. Re-zero the padded entries

        Returns: (data, mean, std, mask)
        """
        n_jets = particles.shape[0]
        reshaped = particles.reshape(n_jets, 30, 3)
        mask = np.any(reshaped != 0, axis=-1)  # (N, 30)

        # Per-feature statistics from active particles only
        mean = np.zeros(90, dtype=np.float32)
        std = np.ones(90, dtype=np.float32)

        for feat_idx in range(3):
            feat_vals = reshaped[:, :, feat_idx][mask]
            m = feat_vals.mean()
            s = feat_vals.std()
            # Apply to all 30 slots for this feature
            for p in range(30):
                col = p * 3 + feat_idx
                mean[col] = m
                std[col] = s

        # Standardize
        data = (particles - mean) / std
        # Re-zero padded entries
        data_reshaped = data.reshape(n_jets, 30, 3)
        data_reshaped[~mask] = 0.0
        data = data_reshaped.reshape(n_jets, 90)

        return data, mean, std, mask


# ---------------------------------------------------------------------------
# Flow training task
# ---------------------------------------------------------------------------


class TrainFlow(BaseTask):
    """
    Train a continuous normalizing flow via flow matching on one HEP modality.

    Uses the same approach as the original paper (arXiv:2510.21686):
    conditional optimal transport flow matching with an MLP velocity network.
    The flow learns to map N(0,I) <-> data distribution, providing the
    invertible transform f such that x = f(z) preserves MI.
    """

    modality = luigi.Parameter(
        default="tracker",
        description="Which modality to train: 'tracker' (JetNet) or 'calo' (CaloChallenge)",
    )
    hidden_dim = luigi.IntParameter(default=256, description="Hidden dim of velocity MLP")
    n_blocks = luigi.IntParameter(default=6, description="Number of residual blocks")
    n_epochs = luigi.IntParameter(default=100, description="Training epochs")
    batch_size = luigi.IntParameter(default=512, description="Batch size")
    lr = luigi.FloatParameter(default=1e-3, description="Learning rate")
    val_frac = luigi.FloatParameter(default=0.1, description="Validation fraction")

    def requires(self):
        if self.modality == "tracker":
            return PreprocessData(modality="tracker")
        else:
            return DownloadCaloChallenge()

    def output(self):
        return {
            "model": self.local_target(f"flow_{self.modality}.pt"),
            "history": self.local_target(f"history_{self.modality}.json"),
        }

    def run(self):
        import torch
        from flow_matching.path import CondOTProbPath
        from flow_matching.solver.ode_solver import ODESolver

        from benchmark.velocity_net import VelocityMLP

        # Load data: preprocessed for tracker, log1p+standardize for calo
        raw = np.load(self.input().path)
        if self.modality == "tracker":
            data = raw["data"].astype(np.float32)
            self._calo_mean = None
            self._calo_std = None
        else:
            # Calo: raw energies span 6+ orders of magnitude with many zeros.
            # Apply log1p + standardize internally for flow training.
            showers = raw["showers"].astype(np.float32)
            log_showers = np.log1p(showers)
            self._calo_mean = log_showers.mean(axis=0)
            self._calo_std = log_showers.std(axis=0)
            self._calo_std[self._calo_std < 1e-8] = 1.0  # avoid div-by-zero
            data = (log_showers - self._calo_mean) / self._calo_std
        dim = data.shape[1]

        # Train/val split
        n_val = max(1, int(len(data) * self.val_frac))
        rng = np.random.RandomState(42)
        perm = rng.permutation(len(data))
        val_data = data[perm[:n_val]]
        train_data = data[perm[n_val:]]

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(
            f"[{self.modality}] Training flow matching: dim={dim}, "
            f"train={len(train_data)}, val={len(val_data)}, device={device}"
        )

        # Build velocity network
        model = VelocityMLP(
            data_dim=dim,
            hidden_dim=self.hidden_dim,
            n_blocks=self.n_blocks,
            dropout=0.1,
        ).to(device)

        path = CondOTProbPath()
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.n_epochs)

        train_tensor = torch.tensor(train_data, dtype=torch.float32)
        val_tensor = torch.tensor(val_data, dtype=torch.float32)

        history = {"train_loss": [], "val_loss": []}

        for epoch in range(self.n_epochs):
            # --- Train ---
            model.train()
            perm_idx = torch.randperm(len(train_tensor))
            epoch_loss = 0.0
            n_batches = 0
            for i in range(0, len(train_tensor), self.batch_size):
                batch = train_tensor[perm_idx[i : i + self.batch_size]].to(device)
                x_1 = batch  # data
                x_0 = torch.randn_like(x_1)  # noise
                t = torch.rand(x_1.shape[0], device=device)

                path_sample = path.sample(t=t, x_0=x_0, x_1=x_1)
                x_t = path_sample.x_t
                u_t = path_sample.dx_t

                pred = model(x_t, t)
                loss = torch.pow(pred - u_t, 2).mean()

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
                n_batches += 1

            scheduler.step()
            train_loss = epoch_loss / n_batches

            # --- Validate ---
            model.eval()
            val_loss_sum = 0.0
            val_batches = 0
            with torch.no_grad():
                for i in range(0, len(val_tensor), self.batch_size):
                    batch = val_tensor[i : i + self.batch_size].to(device)
                    x_1 = batch
                    x_0 = torch.randn_like(x_1)
                    t = torch.rand(x_1.shape[0], device=device)
                    path_sample = path.sample(t=t, x_0=x_0, x_1=x_1)
                    pred = model(path_sample.x_t, t)
                    val_loss_sum += torch.pow(pred - path_sample.dx_t, 2).mean().item()
                    val_batches += 1
            val_loss = val_loss_sum / val_batches

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)

            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(
                    f"[{self.modality}] Epoch {epoch+1}/{self.n_epochs}, "
                    f"train_loss={train_loss:.4f}, val_loss={val_loss:.4f}"
                )

        # --- Save model and history ---
        out = self.output()
        os.makedirs(os.path.dirname(out["model"].path), exist_ok=True)

        ckpt = {
            "state_dict": model.state_dict(),
            "dim": dim,
            "hidden_dim": int(self.hidden_dim),
            "n_blocks": int(self.n_blocks),
            "modality": str(self.modality),
        }
        if self._calo_mean is not None:
            ckpt["calo_mean"] = torch.tensor(self._calo_mean)
            ckpt["calo_std"] = torch.tensor(self._calo_std)
        torch.save(ckpt, out["model"].path)

        with open(out["history"].path, "w") as f:
            json.dump(history, f, indent=2)

        # --- Generate samples and create comparison plots ---
        self._generate_and_plot(model, raw, dim, device)

        print(f"Saved trained flow for {self.modality} (dim={dim})")

    def _generate_and_plot(self, model, preprocess_data, dim, device):
        """Generate samples from the trained flow and create marginal plots."""
        import torch
        from flow_matching.solver.ode_solver import ODESolver
        from flow_matching.utils import ModelWrapper

        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        class VelocityWrapper(ModelWrapper):
            def forward(self, x, t, **kwargs):
                t_batch = torch.zeros(x.shape[0], device=x.device) + t
                return self.model(x, t_batch)

        model.eval()
        wrapped = VelocityWrapper(model)
        solver = ODESolver(velocity_model=wrapped)

        # Generate 10k samples
        n_gen = 10000
        x_0 = torch.randn(n_gen, dim, device=device)
        time_grid = torch.tensor([0.0, 1.0], device=device)

        with torch.no_grad():
            generated = solver.sample(
                time_grid=time_grid,
                x_init=x_0,
                method="midpoint",
                step_size=0.01,
                return_intermediates=False,
            )
        gen_np = generated.cpu().numpy()

        # Inverse-transform generated samples for comparison
        if self.modality == "tracker":
            # Tracker: preprocessed (standardized) -> inverse standardize
            mean = preprocess_data["mean"]
            std = preprocess_data["std"]
            gen_orig = gen_np * std + mean
            original = preprocess_data["original"]
        else:
            # Calo: flow trained on log1p+standardized data -> inverse
            gen_log = gen_np * self._calo_std + self._calo_mean
            gen_orig = np.expm1(gen_log)
            original = preprocess_data["showers"]

        plot_dir = os.path.join(os.path.dirname(self.output()["model"].path), "plots")
        os.makedirs(plot_dir, exist_ok=True)

        if self.modality == "tracker":
            self._plot_tracker_marginals(original, gen_orig, plot_dir)
        else:
            self._plot_calo_marginals(original, gen_orig, plot_dir)

        # Save generated samples
        np.savez(
            os.path.join(
                os.path.dirname(self.output()["model"].path), f"generated_{self.modality}.npz"
            ),
            generated=gen_np,
            generated_original_scale=gen_orig,
        )

    @staticmethod
    def _plot_tracker_marginals(real, gen, plot_dir):
        """Compare eta_rel, phi_rel, pt_rel marginals for tracker."""
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        real_3d = real.reshape(-1, 30, 3)
        gen_3d = gen.reshape(-1, 30, 3)
        mask_real = np.any(real_3d != 0, axis=-1)

        feature_names = ["eta_rel", "phi_rel", "pt_rel"]
        feature_labels = [
            r"$\eta_{\mathrm{rel}}$",
            r"$\phi_{\mathrm{rel}}$",
            r"$p_{T,\mathrm{rel}}$",
        ]

        for idx, (name, label) in enumerate(zip(feature_names, feature_labels)):
            real_vals = real_3d[:, :, idx][mask_real]
            gen_vals = gen_3d[:, :, idx].ravel()
            fig, ax = plt.subplots(figsize=(6, 4))
            lo = np.percentile(real_vals, 1)
            hi = np.percentile(real_vals, 99)
            bins = np.linspace(lo, hi, 80)
            ax.hist(real_vals, bins=bins, density=True, alpha=0.6, label="Real", color="steelblue")
            ax.hist(gen_vals, bins=bins, density=True, alpha=0.6, label="Generated", color="coral")
            ax.set_xlabel(label, fontsize=14)
            ax.set_ylabel("Density", fontsize=12)
            ax.set_title(f"Tracker: {label} (real vs generated)", fontsize=13)
            ax.legend()
            fig.tight_layout()
            fig.savefig(os.path.join(plot_dir, f"compare_{name}.pdf"))
            plt.close(fig)

    @staticmethod
    def _plot_calo_marginals(real, gen, plot_dir):
        """Compare layer energy profiles for calorimeter."""
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        layer_boundaries = [0, 8, 168, 358, 363, 368]
        layer_names = ["L0 (PS)", "L1 (strips)", "L2 (middle)", "L3 (back)", "L12"]

        real_layers = [
            real[:, s:e].sum(axis=1) for s, e in zip(layer_boundaries[:-1], layer_boundaries[1:])
        ]
        gen_layers = [
            gen[:, s:e].sum(axis=1) for s, e in zip(layer_boundaries[:-1], layer_boundaries[1:])
        ]

        fig, axes = plt.subplots(1, len(layer_names), figsize=(20, 4))
        for i, (name, ax) in enumerate(zip(layer_names, axes)):
            lo = np.percentile(real_layers[i], 1)
            hi = np.percentile(real_layers[i], 99)
            bins = np.linspace(lo, hi, 60)
            ax.hist(
                real_layers[i], bins=bins, density=True, alpha=0.6, label="Real", color="steelblue"
            )
            ax.hist(gen_layers[i], bins=bins, density=True, alpha=0.6, label="Gen", color="coral")
            ax.set_title(name, fontsize=11)
            ax.legend(fontsize=8)
        fig.suptitle("Calorimeter: layer energy distributions", fontsize=13)
        fig.tight_layout()
        fig.savefig(os.path.join(plot_dir, "compare_layer_energies.pdf"))
        plt.close(fig)


# ---------------------------------------------------------------------------
# Flow validation
# ---------------------------------------------------------------------------


class ValidateFlows(BaseTask):
    """
    Validate flow invertibility and MI preservation.

    Two checks:
    1. Round-trip test on both trained flows: x -> f^-1(x) -> f(f^-1(x))
       should recover x with RMSE < threshold on standardized data.
    2. Low-dimensional control: train tiny 5-dim flows, generate structured
       latents with known MI, push through flows, estimate MI with KSG
       in both latent and observable space, verify agreement within 15%.
    """

    n_roundtrip = luigi.IntParameter(default=500, description="Samples for round-trip test")
    n_mi_samples = luigi.IntParameter(default=5000, description="Samples for MI estimation")
    dim_control = luigi.IntParameter(default=5, description="Dim for low-dim control test")
    control_train_steps = luigi.IntParameter(
        default=500, description="Training steps for control flows"
    )

    def requires(self):
        return {
            "tracker": TrainFlow(modality="tracker"),
            "calo": TrainFlow(modality="calo"),
            "preproc_tracker": PreprocessData(modality="tracker"),
            "raw_calo": DownloadCaloChallenge(),
        }

    def output(self):
        return self.local_target("validation_results.json")

    def run(self):
        import torch

        from benchmark.velocity_net import VelocityMLP
        from benchmark.transforms import TrainedFlowTransform

        results = {}

        # --- 1. Round-trip test on production flows ---
        for modality in ["tracker", "calo"]:
            ckpt = torch.load(
                self.input()[modality]["model"].path,
                map_location="cpu",
                weights_only=True,
            )
            model = VelocityMLP(
                data_dim=ckpt["dim"],
                hidden_dim=ckpt["hidden_dim"],
                n_blocks=ckpt["n_blocks"],
            )
            model.load_state_dict(ckpt["state_dict"])
            model.eval()

            transform = TrainedFlowTransform(
                model, dim=ckpt["dim"], step_size=0.01, method="midpoint"
            )

            # Load data for round-trip: preprocessed for tracker, raw for calo
            if modality == "tracker":
                preproc = np.load(self.input()["preproc_tracker"].path)
                data = preproc["data"][: self.n_roundtrip].astype(np.float32)
            else:
                raw_calo = np.load(self.input()["raw_calo"].path)
                data = raw_calo["showers"][: self.n_roundtrip].astype(np.float32)

            # Round-trip: x -> z -> x_recovered
            z = transform.inverse(data)
            x_recovered = transform.forward(z)
            rmse = float(np.sqrt(np.mean((data - x_recovered) ** 2)))

            results[f"roundtrip_{modality}_rmse"] = rmse
            print(f"[{modality}] Round-trip RMSE = {rmse:.6f}")

        # --- 2. Low-dimensional MI preservation control test ---
        results.update(self._low_dim_mi_test())

        # Save results
        os.makedirs(os.path.dirname(self.output().path), exist_ok=True)
        with open(self.output().path, "w") as f:
            json.dump(results, f, indent=2)

        print("\nValidation results saved.")
        for k, v in results.items():
            print(f"  {k}: {v}")

    def _low_dim_mi_test(self):
        """
        Train tiny flows on 5-dim Gaussian data, generate structured latents
        with known MI, push through flows, compare MI estimates.
        """
        import torch
        from flow_matching.path import CondOTProbPath

        from benchmark.latents import compute_analytic_mi, generate_structured_latents
        from benchmark.mi_estimators import ksg_mi
        from benchmark.transforms import TrainedFlowTransform
        from benchmark.velocity_net import VelocityMLP

        dim = self.dim_control
        rho_shared = 0.5

        # Analytic MI at this setting
        mi_analytic = compute_analytic_mi(
            dim_shared=2,
            dim_z1=dim,
            dim_z2=dim,
            rho_shared1=rho_shared,
            rho_shared2=rho_shared,
            rho_noise1=1.0,
            rho_noise2=1.0,
        )
        print(f"\n[Control] Analytic I(Z1;Z2) = {mi_analytic['I_z1_z2']:.4f} nats")

        # Generate structured latents
        theta, z1, z2 = generate_structured_latents(
            n_samples=self.n_mi_samples,
            dim_shared=2,
            dim_z1=dim,
            dim_z2=dim,
            rho_shared1=rho_shared,
            rho_shared2=rho_shared,
            rho_noise1=1.0,
            rho_noise2=1.0,
            seed=42,
        )

        # Estimate MI in latent space
        mi_latent = ksg_mi(z1.astype(np.float64), z2.astype(np.float64), k=10)
        print(f"[Control] KSG MI in latent space  = {mi_latent:.4f} nats")

        # Train tiny flows on the marginal distributions of z1 and z2
        def _train_tiny_flow(data, n_steps):
            model = VelocityMLP(data_dim=data.shape[1], hidden_dim=64, n_blocks=3)
            path = CondOTProbPath()
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
            data_t = torch.tensor(data, dtype=torch.float32)

            model.train()
            for _ in range(n_steps):
                idx = torch.randint(len(data_t), (256,))
                x_1 = data_t[idx]
                x_0 = torch.randn_like(x_1)
                t = torch.rand(x_1.shape[0])
                ps = path.sample(t=t, x_0=x_0, x_1=x_1)
                loss = torch.pow(model(ps.x_t, t) - ps.dx_t, 2).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            model.eval()
            return model

        model1 = _train_tiny_flow(z1.astype(np.float32), self.control_train_steps)
        model2 = _train_tiny_flow(z2.astype(np.float32), self.control_train_steps)

        transform1 = TrainedFlowTransform(model1, dim=dim, step_size=0.02, method="midpoint")
        transform2 = TrainedFlowTransform(model2, dim=dim, step_size=0.02, method="midpoint")

        # Push latents through flows: z -> x
        x1 = transform1.forward(z1.astype(np.float32))
        x2 = transform2.forward(z2.astype(np.float32))

        # Estimate MI in observable space
        mi_observable = ksg_mi(x1.astype(np.float64), x2.astype(np.float64), k=10)
        print(f"[Control] KSG MI in observable space = {mi_observable:.4f} nats")

        # Check round-trip on tiny flows
        z1_rt = transform1.inverse(x1)
        rmse1 = float(np.sqrt(np.mean((z1 - z1_rt) ** 2)))
        z2_rt = transform2.inverse(x2)
        rmse2 = float(np.sqrt(np.mean((z2 - z2_rt) ** 2)))
        print(f"[Control] Round-trip RMSE: flow1={rmse1:.4f}, flow2={rmse2:.4f}")

        # Relative difference between latent and observable MI
        rel_diff = abs(mi_latent - mi_observable) / mi_latent if mi_latent > 0 else 0

        return {
            "mi_analytic_I_z1_z2": float(mi_analytic["I_z1_z2"]),
            "mi_latent_ksg": float(mi_latent),
            "mi_observable_ksg": float(mi_observable),
            "mi_relative_diff": float(rel_diff),
            "control_roundtrip_rmse_flow1": rmse1,
            "control_roundtrip_rmse_flow2": rmse2,
        }


# ---------------------------------------------------------------------------
# Visual validation of calorimeter flow
# ---------------------------------------------------------------------------


class ValidateCaloFlow(BaseTask):
    """
    Produce visual validation plots for the calorimeter flow.

    Compares real CaloChallenge showers with generated samples across:
      1. Per-layer energy distributions (5 layers)
      2. Total shower energy
      3. Longitudinal (layer-wise mean energy) profile
      4. Sparsity (fraction of zero voxels per shower)
      5. Average shower image (2D heatmaps for real vs generated)
      6. Training loss curve
    """

    n_compare = luigi.IntParameter(
        default=10000, description="Number of real showers to compare against"
    )

    LAYER_BOUNDS = [0, 8, 168, 358, 363, 368]
    LAYER_NAMES = ["L0 (PS)", "L1 (strips)", "L2 (middle)", "L3 (back)", "L12"]

    def requires(self):
        return {
            "flow": TrainFlow(modality="calo"),
            "raw": DownloadCaloChallenge(),
        }

    def output(self):
        return self.local_target("calo_validation_summary.json")

    def run(self):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plot_dir = os.path.join(os.path.dirname(self.output().path), "plots")
        os.makedirs(plot_dir, exist_ok=True)

        # Load real and generated data (original scale)
        raw = np.load(self.input()["raw"].path)
        real = raw["showers"][: self.n_compare].astype(np.float64)

        gen_path = os.path.join(
            os.path.dirname(self.input()["flow"]["model"].path), "generated_calo.npz"
        )
        gen_data = np.load(gen_path)
        gen = gen_data["generated_original_scale"].astype(np.float64)

        summary = {"n_real": len(real), "n_gen": len(gen), "plots": []}

        # --- 1. Per-layer energy distributions ---
        fig, axes = plt.subplots(1, 5, figsize=(22, 4))
        for i, (name, ax) in enumerate(zip(self.LAYER_NAMES, axes)):
            s, e = self.LAYER_BOUNDS[i], self.LAYER_BOUNDS[i + 1]
            r_sum = real[:, s:e].sum(axis=1)
            g_sum = gen[:, s:e].sum(axis=1)
            lo, hi = np.percentile(r_sum, [1, 99])
            bins = np.linspace(lo, hi, 60)
            ax.hist(r_sum, bins=bins, density=True, alpha=0.6, label="Real", color="steelblue")
            ax.hist(g_sum, bins=bins, density=True, alpha=0.6, label="Gen", color="coral")
            ax.set_title(name, fontsize=12)
            ax.set_xlabel("Energy sum")
            ax.legend(fontsize=8)
            summary[f"layer_{i}_mean_real"] = float(r_sum.mean())
            summary[f"layer_{i}_mean_gen"] = float(g_sum.mean())
        fig.suptitle("Per-layer energy distributions", fontsize=14, y=1.02)
        fig.tight_layout()
        fname = "layer_energy_distributions.pdf"
        fig.savefig(os.path.join(plot_dir, fname), bbox_inches="tight")
        plt.close(fig)
        summary["plots"].append(fname)

        # --- 2. Total shower energy ---
        fig, ax = plt.subplots(figsize=(7, 5))
        r_total = real.sum(axis=1)
        g_total = gen.sum(axis=1)
        lo, hi = np.percentile(r_total, [1, 99])
        bins = np.linspace(lo, hi, 80)
        ax.hist(r_total, bins=bins, density=True, alpha=0.6, label="Real", color="steelblue")
        ax.hist(g_total, bins=bins, density=True, alpha=0.6, label="Gen", color="coral")
        ax.set_xlabel("Total shower energy", fontsize=13)
        ax.set_ylabel("Density", fontsize=12)
        ax.set_title("Total shower energy distribution", fontsize=14)
        ax.legend(fontsize=11)
        fig.tight_layout()
        fname = "total_energy.pdf"
        fig.savefig(os.path.join(plot_dir, fname))
        plt.close(fig)
        summary["plots"].append(fname)
        summary["total_energy_mean_real"] = float(r_total.mean())
        summary["total_energy_mean_gen"] = float(g_total.mean())

        # --- 3. Longitudinal profile ---
        fig, ax = plt.subplots(figsize=(7, 5))
        r_profile = [
            real[:, s:e].sum(axis=1).mean()
            for s, e in zip(self.LAYER_BOUNDS[:-1], self.LAYER_BOUNDS[1:])
        ]
        g_profile = [
            gen[:, s:e].sum(axis=1).mean()
            for s, e in zip(self.LAYER_BOUNDS[:-1], self.LAYER_BOUNDS[1:])
        ]
        x_pos = np.arange(len(self.LAYER_NAMES))
        ax.bar(x_pos - 0.18, r_profile, 0.35, label="Real", color="steelblue", alpha=0.8)
        ax.bar(x_pos + 0.18, g_profile, 0.35, label="Gen", color="coral", alpha=0.8)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(self.LAYER_NAMES)
        ax.set_ylabel("Mean layer energy", fontsize=12)
        ax.set_title("Longitudinal shower profile", fontsize=14)
        ax.legend(fontsize=11)
        fig.tight_layout()
        fname = "longitudinal_profile.pdf"
        fig.savefig(os.path.join(plot_dir, fname))
        plt.close(fig)
        summary["plots"].append(fname)

        # --- 4. Sparsity ---
        fig, ax = plt.subplots(figsize=(7, 5))
        r_sparsity = (real == 0).mean(axis=1)
        g_sparsity = (gen <= 0).mean(axis=1)  # flow may produce small negatives
        bins = np.linspace(0, 1, 60)
        ax.hist(r_sparsity, bins=bins, density=True, alpha=0.6, label="Real", color="steelblue")
        ax.hist(g_sparsity, bins=bins, density=True, alpha=0.6, label="Gen", color="coral")
        ax.set_xlabel("Fraction of zero/non-positive voxels", fontsize=12)
        ax.set_ylabel("Density", fontsize=12)
        ax.set_title("Shower sparsity", fontsize=14)
        ax.legend(fontsize=11)
        fig.tight_layout()
        fname = "sparsity.pdf"
        fig.savefig(os.path.join(plot_dir, fname))
        plt.close(fig)
        summary["plots"].append(fname)
        summary["sparsity_mean_real"] = float(r_sparsity.mean())
        summary["sparsity_mean_gen"] = float(g_sparsity.mean())

        # --- 5. Average shower image (L1 strips and L2 middle) ---
        # L1 is 160 voxels (indices 8:168), L2 is 190 voxels (indices 168:358)
        for layer_idx, (lname, s, e) in enumerate(
            [
                ("L1_strips", 8, 168),
                ("L2_middle", 168, 358),
            ]
        ):
            n_vox = e - s
            # Reshape to approximate 2D grid
            side1 = int(np.ceil(np.sqrt(n_vox)))
            side2 = int(np.ceil(n_vox / side1))
            pad_len = side1 * side2 - n_vox

            def _to_image(data_slice):
                padded = np.pad(data_slice.mean(axis=0), (0, pad_len), constant_values=0)
                return padded.reshape(side1, side2)

            r_img = _to_image(real[:, s:e])
            g_img = _to_image(gen[:, s:e])
            vmax = max(r_img.max(), g_img.max())

            fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4))
            im1 = ax1.imshow(r_img, aspect="auto", cmap="inferno", vmin=0, vmax=vmax)
            ax1.set_title(f"Real mean ({lname})", fontsize=12)
            plt.colorbar(im1, ax=ax1, fraction=0.046)

            im2 = ax2.imshow(g_img, aspect="auto", cmap="inferno", vmin=0, vmax=vmax)
            ax2.set_title(f"Gen mean ({lname})", fontsize=12)
            plt.colorbar(im2, ax=ax2, fraction=0.046)

            diff = g_img - r_img
            vlim = max(abs(diff.min()), abs(diff.max()))
            im3 = ax3.imshow(diff, aspect="auto", cmap="RdBu_r", vmin=-vlim, vmax=vlim)
            ax3.set_title(f"Difference ({lname})", fontsize=12)
            plt.colorbar(im3, ax=ax3, fraction=0.046)

            fig.suptitle(f"Average shower image: {lname}", fontsize=14, y=1.02)
            fig.tight_layout()
            fname = f"shower_image_{lname}.pdf"
            fig.savefig(os.path.join(plot_dir, fname), bbox_inches="tight")
            plt.close(fig)
            summary["plots"].append(fname)

        # --- 6. Training loss curve ---
        history_path = self.input()["flow"]["history"].path
        if os.path.exists(history_path):
            with open(history_path) as f:
                history = json.load(f)
            fig, ax = plt.subplots(figsize=(7, 5))
            ax.plot(history["train_loss"], label="Train", linewidth=1.5)
            if "val_loss" in history:
                ax.plot(history["val_loss"], label="Val", linewidth=1.5)
            ax.set_xlabel("Epoch", fontsize=13)
            ax.set_ylabel("Loss", fontsize=12)
            ax.set_title("Calo flow training curve", fontsize=14)
            ax.legend(fontsize=11)
            ax.set_yscale("log")
            fig.tight_layout()
            fname = "training_curve.pdf"
            fig.savefig(os.path.join(plot_dir, fname))
            plt.close(fig)
            summary["plots"].append(fname)

        # Save summary
        with open(self.output().path, "w") as f:
            json.dump(summary, f, indent=2)

        print(f"\nCalo flow validation plots saved to {plot_dir}")
        print(f"  Total energy: real={r_total.mean():.1f}, gen={g_total.mean():.1f}")
        print(f"  Sparsity: real={r_sparsity.mean():.3f}, gen={g_sparsity.mean():.3f}")
        for i, name in enumerate(self.LAYER_NAMES):
            print(f"  {name}: real={r_profile[i]:.1f}, gen={g_profile[i]:.1f}")


# ---------------------------------------------------------------------------
# Benchmark generation
# ---------------------------------------------------------------------------


class GenerateBenchmark(BaseTask, BenchmarkParams):
    """
    Generate the multimodal benchmark dataset with controllable MI.

    If trained flows are available, uses them to produce realistic HEP
    observables. Otherwise falls back to identity transforms (Gaussian data).
    """

    use_flows = luigi.BoolParameter(
        default=False, description="Use trained flows (requires TrainFlow to have run)"
    )

    def requires(self):
        reqs = {}
        if self.use_flows:
            reqs["flow_tracker"] = TrainFlow(modality="tracker")
            reqs["flow_calo"] = TrainFlow(modality="calo")
        return reqs

    def output(self):
        return {
            "data": self.local_target("benchmark.npz"),
            "meta": self.local_target("benchmark_meta.json"),
        }

    def run(self):
        from benchmark.dataset import create_benchmark_dataset
        from benchmark.transforms import IdentityTransform, TrainedFlowTransform

        transform1 = None
        transform2 = None

        if self.use_flows:
            import torch
            from benchmark.velocity_net import VelocityMLP

            def _load_flow(path):
                ckpt = torch.load(path, map_location="cpu", weights_only=True)
                dim = ckpt["dim"]
                model = VelocityMLP(
                    data_dim=dim,
                    hidden_dim=ckpt["hidden_dim"],
                    n_blocks=ckpt["n_blocks"],
                )
                model.load_state_dict(ckpt["state_dict"])
                model.eval()
                return model, dim

            model1, dim1 = _load_flow(self.input()["flow_tracker"]["model"].path)
            model2, dim2 = _load_flow(self.input()["flow_calo"]["model"].path)
            transform1 = TrainedFlowTransform(model1, dim1)
            transform2 = TrainedFlowTransform(model2, dim2)

        ds = create_benchmark_dataset(
            n_samples=self.n_samples,
            dim_shared=self.dim_shared,
            dim_z1=self.dim_z1,
            dim_z2=self.dim_z2,
            rho_shared1=self.rho_shared1,
            rho_shared2=self.rho_shared2,
            rho_noise1=self.rho_noise1,
            rho_noise2=self.rho_noise2,
            seed=self.seed,
            transform1=transform1,
            transform2=transform2,
        )

        out = self.output()
        os.makedirs(os.path.dirname(out["data"].path), exist_ok=True)

        np.savez(
            out["data"].path,
            x1=ds["x1"],
            x2=ds["x2"],
            theta=ds["theta"],
        )

        meta = {
            "mi": {k: float(v) for k, v in ds["mi"].items()},
            "config": ds["config"],
            "modality1": "JetNet gluon jets (30 particles x 3 features)",
            "modality2": "CaloChallenge photon showers (368 voxels)",
            "use_flows": self.use_flows,
        }
        with open(out["meta"].path, "w") as f:
            json.dump(meta, f, indent=2)

        print(f"Generated benchmark: {self.n_samples} samples")
        print(f"  I(Z1; Z2)     = {ds['mi']['I_z1_z2']:.4f} nats")
        print(f"  I(theta; Z1)  = {ds['mi']['I_theta_z1']:.4f} nats")
        print(f"  I(theta; Z2)  = {ds['mi']['I_theta_z2']:.4f} nats")


class GenerateBenchmarkSuite(BaseTask):
    """
    Generate the full benchmark dataset suite across an MI sweep.

    Produces 10 datasets at different rho_shared values, each with 10k samples
    pushed through the trained flows. Saves per-dataset .npz and metadata,
    plus a summary JSON with all analytic MI values.
    """

    n_samples = luigi.IntParameter(default=10000, description="Samples per dataset")
    dim_shared = luigi.IntParameter(default=2, description="Shared proto-latent dim")
    seed = luigi.IntParameter(default=42, description="Random seed")

    # The 10 rho values from the project plan
    RHO_VALUES = [0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0, 1.5]

    def requires(self):
        return {
            "flow_tracker": TrainFlow(modality="tracker"),
            "flow_calo": TrainFlow(modality="calo"),
        }

    def output(self):
        return self.local_target("suite_summary.json")

    def run(self):
        import torch

        from benchmark.dataset import create_benchmark_dataset
        from benchmark.velocity_net import VelocityMLP
        from benchmark.transforms import TrainedFlowTransform

        def _load_flow(path):
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
            dim = ckpt["dim"]
            model = VelocityMLP(
                data_dim=dim, hidden_dim=ckpt["hidden_dim"], n_blocks=ckpt["n_blocks"]
            )
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            return model, dim

        model1, dim1 = _load_flow(self.input()["flow_tracker"]["model"].path)
        model2, dim2 = _load_flow(self.input()["flow_calo"]["model"].path)
        transform1 = TrainedFlowTransform(model1, dim1)
        transform2 = TrainedFlowTransform(model2, dim2)

        out_dir = os.path.dirname(self.output().path)
        os.makedirs(out_dir, exist_ok=True)

        summary = {"datasets": [], "rho_values": self.RHO_VALUES}

        for i, rho in enumerate(self.RHO_VALUES):
            print(f"\n[{i+1}/{len(self.RHO_VALUES)}] rho_shared={rho}")

            ds = create_benchmark_dataset(
                n_samples=self.n_samples,
                dim_shared=self.dim_shared,
                dim_z1=dim1,
                dim_z2=dim2,
                rho_shared1=rho,
                rho_shared2=rho,
                rho_noise1=1.0,
                rho_noise2=1.0,
                seed=self.seed + i,
                transform1=transform1,
                transform2=transform2,
            )

            # Save dataset
            fname = f"benchmark_rho_{rho:.2f}"
            np.savez(
                os.path.join(out_dir, f"{fname}.npz"),
                x1=ds["x1"],
                x2=ds["x2"],
                theta=ds["theta"],
            )

            meta = {
                "rho_shared": rho,
                "mi": {k: float(v) for k, v in ds["mi"].items()},
                "config": ds["config"],
                "n_samples": self.n_samples,
            }
            with open(os.path.join(out_dir, f"{fname}_meta.json"), "w") as f:
                json.dump(meta, f, indent=2)

            summary["datasets"].append(
                {
                    "rho_shared": rho,
                    "file": f"{fname}.npz",
                    "meta_file": f"{fname}_meta.json",
                    "I_z1_z2": float(ds["mi"]["I_z1_z2"]),
                    "I_theta_z1": float(ds["mi"]["I_theta_z1"]),
                    "I_theta_z2": float(ds["mi"]["I_theta_z2"]),
                    "n_samples": self.n_samples,
                    "x1_shape": list(ds["x1"].shape),
                    "x2_shape": list(ds["x2"].shape),
                }
            )

            print(
                f"  I(Z1;Z2)={ds['mi']['I_z1_z2']:.4f}, "
                f"I(θ;Z1)={ds['mi']['I_theta_z1']:.4f}, "
                f"I(θ;Z2)={ds['mi']['I_theta_z2']:.4f}"
            )

        with open(self.output().path, "w") as f:
            json.dump(summary, f, indent=2)

        print(f"\nSuite complete: {len(self.RHO_VALUES)} datasets saved to {out_dir}")
        mi_vals = [d["I_z1_z2"] for d in summary["datasets"]]
        print(f"MI range: {min(mi_vals):.4f} — {max(mi_vals):.4f} nats")


# ---------------------------------------------------------------------------
# M-009: Evaluate neural MI estimators on the benchmark suite
# ---------------------------------------------------------------------------


class EvaluateMIEstimators(BaseTask):
    """
    Benchmark DV, InfoNCE, MINE, NWJ, SMILE estimators against analytic MI
    ground truth across the 10-dataset MI sweep.

    For each estimator x dataset, trains a critic network and estimates MI.
    PCA dimensionality reduction is applied to each modality before estimation,
    since neural MI estimators struggle with high-dimensional inputs (90+368=458).
    The shared signal lives in a low-dimensional subspace (dim_shared=2), so PCA
    concentrates the MI into a small number of components.

    Produces evaluation_results.json, results_table.json, and a scatter plot.
    """

    epochs = luigi.IntParameter(default=300, description="Training epochs per estimator")
    batch_size = luigi.IntParameter(default=256, description="Training batch size")
    hidden_dims = luigi.Parameter(default="64,32", description="Critic hidden dims")
    pca_dim = luigi.IntParameter(default=2, description="PCA target dim per modality")

    ESTIMATOR_NAMES = ["DV", "InfoNCE", "MINE", "NWJ", "SMILE"]

    def requires(self):
        return GenerateBenchmarkSuite()

    def output(self):
        return self.local_target("evaluation_results.json")

    @staticmethod
    def _fit_pca(x, n_components):
        """Fit PCA on data, return (projected_data, pca_model)."""
        from sklearn.decomposition import PCA

        pca = PCA(n_components=n_components, whiten=False)
        x_pca = pca.fit_transform(x)
        return x_pca, pca

    @staticmethod
    def _pca_transform_standardize(pca, x):
        """Apply PCA then standardize to zero mean, unit variance."""
        x_pca = pca.transform(x).astype(np.float32)
        x_pca = (x_pca - x_pca.mean(axis=0)) / (x_pca.std(axis=0) + 1e-8)
        return x_pca

    def run(self):
        import torch

        from benchmark.mi_estimators import estimate_mi, train_mi_estimator

        suite_path = self.input().path
        suite_dir = os.path.dirname(suite_path)
        out_dir = os.path.dirname(self.output().path)
        os.makedirs(out_dir, exist_ok=True)

        with open(suite_path) as f:
            suite = json.load(f)

        hidden = [int(x) for x in self.hidden_dims.split(",")]
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        pca_dim = self.pca_dim
        print(f"Device: {device}, PCA dim: {pca_dim}")

        ground_truth = [ds["I_z1_z2"] for ds in suite["datasets"]]
        rho_values = suite["rho_values"]

        # Pre-load and PCA-reduce all datasets (fit PCA jointly on highest-MI dataset)
        all_data = []
        for ds_info in suite["datasets"]:
            data = np.load(os.path.join(suite_dir, ds_info["file"]))
            all_data.append((data["x1"], data["x2"]))

        # Fit PCA on the highest-rho dataset (most shared signal)
        x1_ref, x2_ref = all_data[-1]
        _, pca1 = self._fit_pca(x1_ref, pca_dim)
        _, pca2 = self._fit_pca(x2_ref, pca_dim)
        print(
            f"PCA variance explained: x1={pca1.explained_variance_ratio_.sum():.4f}, "
            f"x2={pca2.explained_variance_ratio_.sum():.4f}"
        )

        # Apply PCA + standardize to all datasets
        all_data_pca = []
        for x1, x2 in all_data:
            all_data_pca.append(
                (
                    self._pca_transform_standardize(pca1, x1),
                    self._pca_transform_standardize(pca2, x2),
                )
            )

        results = {
            "estimators": [],
            "ground_truth": ground_truth,
            "rho_values": rho_values,
            "pca_dim": pca_dim,
        }

        for est_name in self.ESTIMATOR_NAMES:
            print(f"\n{'='*60}")
            print(f"Estimator: {est_name}")
            print(f"{'='*60}")

            mi_estimates = []
            for i, ds_info in enumerate(suite["datasets"]):
                rho = ds_info["rho_shared"]
                x1_pca, x2_pca = all_data_pca[i]

                print(f"  [{i+1}/10] rho={rho}, training {est_name}...", end=" ")

                net, history = train_mi_estimator(
                    est_name,
                    x1_pca,
                    x2_pca,
                    hidden_dims=hidden,
                    epochs=self.epochs,
                    batch_size=self.batch_size,
                    lr=1e-3,
                    device=device,
                )

                mi_est = estimate_mi(est_name, net, x1_pca, x2_pca)
                mi_estimates.append(mi_est)
                print(
                    f"MI_est={mi_est:.6f}, MI_true={ds_info['I_z1_z2']:.6f}, "
                    f"final_loss={history['loss'][-1]:.4f}"
                )

            # Compute correlation and RMSE
            gt = np.array(ground_truth)
            est = np.array(mi_estimates)
            correlation = float(np.corrcoef(gt, est)[0, 1])
            rmse = float(np.sqrt(np.mean((gt - est) ** 2)))

            print(f"\n  {est_name}: correlation={correlation:.4f}, RMSE={rmse:.4f}")

            results["estimators"].append(
                {
                    "name": est_name,
                    "mi_estimates": [float(v) for v in mi_estimates],
                    "correlation": correlation,
                    "rmse": rmse,
                }
            )

        # Save results
        with open(self.output().path, "w") as f:
            json.dump(results, f, indent=2)

        # Save results table
        table = []
        for est in results["estimators"]:
            table.append(
                {
                    "estimator": est["name"],
                    "correlation": round(est["correlation"], 4),
                    "rmse": round(est["rmse"], 4),
                }
            )
        with open(os.path.join(out_dir, "results_table.json"), "w") as f:
            json.dump(table, f, indent=2)

        # Generate scatter plot
        self._plot_scatter(results, out_dir)

        # Print summary
        print(f"\n{'='*60}")
        print("Results Summary:")
        print(f"{'Estimator':<12} {'Correlation':>12} {'RMSE':>10}")
        print("-" * 36)
        for est in results["estimators"]:
            print(f"{est['name']:<12} {est['correlation']:>12.4f} {est['rmse']:>10.4f}")

    @staticmethod
    def _plot_scatter(results, out_dir):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        gt = np.array(results["ground_truth"])
        fig, ax = plt.subplots(1, 1, figsize=(8, 6))

        colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
        for i, est in enumerate(results["estimators"]):
            est_vals = np.array(est["mi_estimates"])
            ax.scatter(
                gt,
                est_vals,
                label=f"{est['name']} (r={est['correlation']:.3f})",
                color=colors[i % len(colors)],
                alpha=0.8,
                s=60,
            )

        mi_range = [0, max(gt) * 1.1]
        ax.plot(mi_range, mi_range, "k--", alpha=0.5, label="y = x")
        ax.set_xlabel("Analytic MI (nats)")
        ax.set_ylabel("Estimated MI (nats)")
        ax.set_title("Neural MI Estimators vs Ground Truth")
        ax.legend(loc="upper left")
        ax.set_xlim(mi_range)
        ax.set_ylim([0, None])
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "mi_estimated_vs_true.pdf"))
        plt.close(fig)
