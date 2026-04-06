# HEP Multimodal Benchmark with Controllable Mutual Information

Reimplementation of Hashmani et al. (arXiv:2510.21686) adapted for HEP modalities:
- Modality 1 (Tracker): JetNet gluon jets (d=90)
- Modality 2 (Calorimeter): CaloChallenge photon showers (d=368)

## Setup

```shell
source setup.sh
```

## Pipeline

### 1. Download JetNet gluon jets

Download 50k gluon jets from JetNet (30 particles x 3 features), flatten to (N, 90),
and produce marginal distribution plots for eta_rel, phi_rel, pT_rel.

```shell
# Full run (50k jets)
law run benchmark.law_tasks.DownloadJetNet --jet-type g --n-jets 50000 --local-scheduler

# Quick test (10k jets)
law run benchmark.law_tasks.DownloadJetNet --jet-type g --n-jets 10000 --local-scheduler
```

### 2. Download CaloChallenge photon showers

Download CaloChallenge Dataset 1 (photon showers, 368 voxels across 5 calorimeter layers)
from Zenodo, and produce diagnostic plots: deposited vs incident energy and layer-wise
energy profiles.

```shell
law run benchmark.law_tasks.DownloadCaloChallenge --local-scheduler
```

### 3. Preprocess and standardize both modalities

Standardize JetNet features (zero-padded particles handled) and CaloChallenge voxels
(log1p transform then standardize). Saves preprocessing parameters (mean, std) for
inverse transforms.

```shell
# Preprocess tracker (JetNet)
law run benchmark.law_tasks.PreprocessData --modality tracker --local-scheduler

# Preprocess calorimeter (CaloChallenge)
law run benchmark.law_tasks.PreprocessData --modality calo --local-scheduler
```

## Tests

```shell
pytest tests/ -v
```

## Docker Setup

Run the Docker container based on the setup in [Nollde/claude-hpc](https://github.com/Nollde/claude-hpc).

```shell
claude-hpc -A m3246 -t 1:00:00 -g 1 -w <your_directory> --agent-image docker.io/jobirk/agent:latest
```
