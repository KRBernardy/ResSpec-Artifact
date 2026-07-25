# ResSpec Artifact

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21502710.svg)](https://doi.org/10.5281/zenodo.21502710)

This repository contains the combined artifact for *ResSpec:
Self-Speculative Decoding via In-Situ Drafting on Residual ReRAM CIM*. It
packages the evaluated simulator and PPA calculator snapshots, experiment and
figure scripts, prompt/data inputs, frozen hardware profiles, reference
measurements, and checksum manifests in one repository.

The
[`zenodo-1.0.0`](https://github.com/KRBernardy/ResSpec-Artifact/tree/zenodo-1.0.0)
tag is a file-for-file Git import of the archived
`resspec-artifact-code.tar.gz` release:

- DOI: [`10.5281/zenodo.21502710`](https://doi.org/10.5281/zenodo.21502710)
- SHA-256: `a66b9008f65411e8767f1f32c1b43ea17cb97a9c12cf1dc2cd81d466d809bbfd`

No model checkpoints are stored in this repository. The exact paper-result
workflow uses hashed evaluated checkpoints pre-staged on the author-provided
review host. Public users can reproduce all deterministic post-processing and
regenerate the seven quantitative figures and four result tables from the
packaged measurements.

## Quick Start

Run the CPU-only replay on Linux or macOS with Python 3.11 or 3.12:

```bash
./artifact/run.sh replay
```

On a Linux machine with an NVIDIA GPU of at least 24 GiB, the public-input path
downloads pinned Qwen3-1.7B and WikiText revisions, runs the packaged
fine-tuner, and freezes a local noise realization:

```bash
RESSPEC_GPUS=0 ./artifact/run.sh retrain
```

The bounded AE command on the provided review host is:

```bash
RESSPEC_GPUS=0 ./artifact/run.sh
```

See [`artifact/README.md`](artifact/README.md) for installation details,
checkpoint layout, RTX 4090 requirements, runtimes, validation gates, shorter
modes, and historical projection provenance.

## Repository Contents

- `artifact/src/selfspec-gpt/`: simulator snapshot based on
  [`pku-lemonade/selfspec-gpt@410c828`](https://github.com/pku-lemonade/selfspec-gpt/tree/410c828609719a6b55b94d7dd2070dbfa448bb0f)
- `artifact/src/selfspec-calculator/`: calculator snapshot based on
  [`pku-lemonade/selfspec-calculator@7bf9552`](https://github.com/pku-lemonade/selfspec-calculator/tree/7bf9552d528795575d2477fcccd3621e675a08b0)
- `artifact/reference/`: packaged raw and intermediate measurements
- `artifact/assets/`: validation data and prompts, excluding model checkpoints
- `scripts/figures/`: paper figure generators and their frozen inputs
- `artifact/src/snapshot.json`: machine-readable source revisions, tree hashes,
  exclusions, and artifact-only portability changes

The Zenodo record identifies the artifact as CC BY-SA 4.0. Embedded third-party
copyright and license notices, including the simulator's BSD-3-Clause license,
are retained in their component directories.
