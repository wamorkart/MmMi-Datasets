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
    n_jets = luigi.IntParameter(default=50000, description="Number of jets to download")

    def output(self):
        return self.local_target(f"jetnet_{self.jet_type}_{self.n_jets}.npz")

    def run(self):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from jetnet.datasets import JetNet

        data_dir = self.local_path("raw")
        os.makedirs(data_dir, exist_ok=True)

        particle_data, jet_data = JetNet.getData(
            jet_type=[self.jet_type],
            data_dir=data_dir,
            particle_features=["etarel", "phirel", "ptrel"],
            num_particles=30,
            split="all",
            download=True,
        )

        # particle_data: (n_jets, 30, 3) -> flatten to (n_jets, 90)
        n = min(len(particle_data), self.n_jets)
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
        import urllib.request

        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        url = "https://zenodo.org/records/8099322/files/dataset_1_photons_1.hdf5"
        raw_dir = self.local_path("raw")
        os.makedirs(raw_dir, exist_ok=True)
        hdf5_path = os.path.join(raw_dir, "dataset_1_photons_1.hdf5")

        # Validate existing file or download fresh
        need_download = True
        if os.path.exists(hdf5_path):
            try:
                with h5py.File(hdf5_path, "r") as f:
                    _ = f["showers"].shape
                need_download = False
            except Exception:
                print("Existing HDF5 file is corrupt, re-downloading...")
                os.remove(hdf5_path)

        if need_download:
            import tempfile

            print(f"Downloading CaloChallenge Dataset 1 from {url}...")
            tmp_fd, tmp_path = tempfile.mkstemp(dir=raw_dir, suffix=".hdf5.tmp")
            os.close(tmp_fd)
            try:
                urllib.request.urlretrieve(url, tmp_path)
                os.rename(tmp_path, hdf5_path)
            except Exception as e:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
                raise RuntimeError(
                    f"Failed to download CaloChallenge data from {url}. "
                    f"You can download manually and place at {hdf5_path}. Error: {e}"
                ) from e

        with h5py.File(hdf5_path, "r") as f:
            showers = f["showers"][:]  # (n_events, 368)
            energies = f["incident_energies"][:]  # (n_events, 1)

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
    Preprocess and standardize one HEP modality.

    - Tracker (JetNet): standardize to zero mean / unit variance,
      with zero-padded particles kept at zero.
    - Calorimeter (CaloChallenge): log1p transform then standardize.

    Saves preprocessing parameters (mean, std) for inverse transforms.
    """

    modality = luigi.Parameter(
        default="tracker",
        description="Which modality to preprocess: 'tracker' (JetNet) or 'calo' (CaloChallenge)",
    )

    def requires(self):
        if self.modality == "tracker":
            return DownloadJetNet()
        else:
            return DownloadCaloChallenge()

    def output(self):
        return self.local_target(f"preprocessed_{self.modality}.npz")

    def run(self):
        raw = np.load(self.input().path)

        if self.modality == "tracker":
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
        else:
            original = raw["showers"].astype(np.float32)  # (N, 368)
            data, mean, std = self._preprocess_calo(original)
            os.makedirs(os.path.dirname(self.output().path), exist_ok=True)
            np.savez(
                self.output().path,
                data=data,
                mean=mean,
                std=std,
                original=original,
            )
            print(f"Preprocessed calo: {data.shape}")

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

    @staticmethod
    def _preprocess_calo(showers):
        """
        Log1p transform then standardize CaloChallenge showers.

        Returns: (data, mean, std)
        """
        log_data = np.log1p(showers).astype(np.float32)
        mean = log_data.mean(axis=0)
        std = log_data.std(axis=0) + 1e-8  # avoid division by zero
        data = (log_data - mean) / std
        return data, mean, std


# ---------------------------------------------------------------------------
# Flow training task
# ---------------------------------------------------------------------------


class TrainFlow(BaseTask):
    """
    Train a normalizing flow on one HEP modality.

    The flow learns to map N(0,I) <-> data distribution, providing the
    invertible transform f such that x = f(z) preserves MI.

    Uses nflows RealNVP architecture.
    """

    modality = luigi.Parameter(
        default="tracker",
        description="Which modality to train: 'tracker' (JetNet) or 'calo' (CaloChallenge)",
    )
    n_flow_layers = luigi.IntParameter(default=8, description="Number of coupling layers")
    hidden_dim = luigi.IntParameter(default=128, description="Hidden dimension in coupling nets")
    n_epochs = luigi.IntParameter(default=50, description="Training epochs")
    batch_size = luigi.IntParameter(default=256, description="Batch size")
    lr = luigi.FloatParameter(default=1e-3, description="Learning rate")

    def requires(self):
        if self.modality == "tracker":
            return DownloadJetNet()
        else:
            return DownloadCaloChallenge()

    def output(self):
        return self.local_target(f"flow_{self.modality}.pt")

    def run(self):
        import torch
        from nflows.distributions import StandardNormal
        from nflows.flows import Flow
        from nflows.transforms import CompositeTransform, ReversePermutation
        from nflows.transforms.coupling import (
            AffineCouplingTransform,
        )
        from nflows.nn.nets import ResidualNet

        # Load data
        data_file = self.input().path
        raw = np.load(data_file)
        if self.modality == "tracker":
            data = raw["particles"].astype(np.float32)
        else:
            data = raw["showers"].astype(np.float32)
            # Log-scale calorimeter energies (avoid log(0))
            data = np.log1p(data)

        # Standardize
        mean = data.mean(axis=0)
        std = data.std(axis=0) + 1e-8
        data = (data - mean) / std

        dim = data.shape[1]
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Build RealNVP flow
        transforms = []
        for _ in range(self.n_flow_layers):
            transforms.append(ReversePermutation(features=dim))
            transforms.append(
                AffineCouplingTransform(
                    mask=torch.arange(dim) % 2,
                    transform_net_create_fn=lambda in_f, out_f: ResidualNet(
                        in_f, out_f, hidden_features=self.hidden_dim, num_blocks=2
                    ),
                )
            )

        flow = Flow(
            transform=CompositeTransform(transforms),
            distribution=StandardNormal([dim]),
        ).to(device)

        optimizer = torch.optim.Adam(flow.parameters(), lr=self.lr)
        dataset = torch.tensor(data, dtype=torch.float32)

        for epoch in range(self.n_epochs):
            perm = torch.randperm(len(dataset))
            epoch_loss = 0.0
            n_batches = 0
            for i in range(0, len(dataset), self.batch_size):
                batch = dataset[perm[i : i + self.batch_size]].to(device)
                optimizer.zero_grad()
                loss = -flow.log_prob(batch).mean()
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
                n_batches += 1
            if (epoch + 1) % 10 == 0:
                print(
                    f"[{self.modality}] Epoch {epoch+1}/{self.n_epochs}, "
                    f"loss={epoch_loss / n_batches:.4f}"
                )

        os.makedirs(os.path.dirname(self.output().path), exist_ok=True)
        torch.save(
            {
                "state_dict": flow.state_dict(),
                "dim": dim,
                "mean": mean,
                "std": std,
                "n_flow_layers": self.n_flow_layers,
                "hidden_dim": self.hidden_dim,
            },
            self.output().path,
        )
        print(f"Saved trained flow for {self.modality} (dim={dim})")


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
            from nflows.distributions import StandardNormal
            from nflows.flows import Flow
            from nflows.transforms import CompositeTransform, ReversePermutation
            from nflows.transforms.coupling import AffineCouplingTransform
            from nflows.nn.nets import ResidualNet

            def _load_flow(path):
                ckpt = torch.load(path, map_location="cpu")
                dim = ckpt["dim"]
                transforms = []
                for _ in range(ckpt["n_flow_layers"]):
                    transforms.append(ReversePermutation(features=dim))
                    transforms.append(
                        AffineCouplingTransform(
                            mask=torch.arange(dim) % 2,
                            transform_net_create_fn=lambda in_f, out_f: ResidualNet(
                                in_f,
                                out_f,
                                hidden_features=ckpt["hidden_dim"],
                                num_blocks=2,
                            ),
                        )
                    )
                flow = Flow(
                    transform=CompositeTransform(transforms),
                    distribution=StandardNormal([dim]),
                )
                flow.load_state_dict(ckpt["state_dict"])
                flow.eval()
                return flow, dim

            flow1, dim1 = _load_flow(self.input()["flow_tracker"].path)
            flow2, dim2 = _load_flow(self.input()["flow_calo"].path)
            transform1 = TrainedFlowTransform(flow1, dim1)
            transform2 = TrainedFlowTransform(flow2, dim2)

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
