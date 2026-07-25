# ResSpec Artifact Evaluation

This directory is the reviewer-facing artifact. It contains frozen snapshots of
`selfspec-gpt` and `selfspec-calculator`, 76 reconstructed sweep/baseline jobs,
the secondary quality and clean/noise evaluations, the two measurements that
previously existed only as inline commands, all plotting scripts, small
datasets, and the hardware/table generators.

## Reviewer Run

The Zenodo artifact contains code, small datasets, saved measurements, and
scripts; it contains no model checkpoints. Exact numerical reproduction uses
the evaluated checkpoints pre-staged on the provided `trifoliate` account:

```bash
RESSPEC_GPUS=0 ./artifact/run.sh
```

The command creates `.artifact-venv`, installs pinned dependencies, hashes the
source and required assets, runs all 118 calculator tests plus four artifact
runner tests, and re-executes the
paper's Qwen3-1.7B/6-bit headline sweep over `K=1,...,10`. It validates the
fresh acceptance distribution, replaces the corresponding frozen measurement,
then reruns the calculator, all seven quantitative figures, and four result
tables. Each GPU result is checked and atomically promoted, so the same command
resumes an interrupted run. Building the manuscript is outside the evaluated
workflow.

The primary outputs are:

- `artifact-output/ae/data/`
- `artifact-output/ae/results/figures/`
- `artifact-output/ae/results/tables/`
- `artifact-output/ae/artifact-report.json`
- `artifact-output/ae/logs/`

The targeted simulator sweep measured approximately 23 hours on one RTX 4090;
allow 25 hours end to end for validation and post-processing. An
interrupted run resumes its completed output, including a fully written
`.partial` result awaiting validation. Its machine-readable report requires the
regenerated headline point to remain within 2% of the paper's accepted-token
mean and within 3% of 28.18k token/s and 2.11x matched-baseline speedup.
Cross-GPU simulator distributions use a 0.02 absolute numerical floor plus a
four-standard-error allowance computed from the two empirical histograms.

The paper run injected seeded write noise into the draft weights on an A100
(SM80). PyTorch's CUDA random-number stream for the same seed is not identical
on an RTX 4090 (SM89), so resampling at runtime changes the physical noise
realization and the acceptance distribution. The default AE profile instead
loads the exact paper realization from the hashed
`model_wikitext_noise_ft_rel10_write_cons_step400_frozen_noise_seed1234_sm80.pth`
checkpoint and disables additional runtime write noise. Its companion metadata
records seed 1234, the three 0.1 standard deviations, source checkpoint hash,
parameter counts, and creation environment. This is a portability encoding of
the original experiment, not a new seed. Greedy decoding is deterministic on a
fixed host, but BF16 kernels can change near-tie argmax decisions between SM80
and SM89 and thereby change later bursts. The count-aware distribution check
handles this platform effect while the separate headline gate remains strict.

On any reviewer-owned Linux or macOS machine, the code-only artifact can
validate itself and regenerate every figure and table from the packaged raw
measurements:

```bash
./artifact/run.sh validate
./artifact/run.sh replay
```

On a reviewer-owned NVIDIA machine, the public-input training path downloads
the original Qwen3-1.7B model and WikiText-103 directly from Hugging Face and
runs the packaged fine-tuner:

```bash
RESSPEC_GPUS=0 ./artifact/run.sh retrain
```

## Prerequisites

- Python 3.11 or 3.12 and network access for first-run package installation
- for exact `ae` mode, the provided Linux `trifoliate` host; it has two RTX
  4090 24 GiB GPUs and pre-staged evaluated checkpoints, and the default profile
  uses one GPU
- for optional public-input retraining on a reviewer-owned machine, one
  CUDA-capable NVIDIA GPU with at least 24 GiB memory and approximately 25 GiB
  free disk

Set `ARTIFACT_PYTHON=/path/to/python3.11` to choose the interpreter for the
core artifact environment. Set `RESSPEC_GPU_PYTHON=/path/to/python` to use an
existing CUDA environment; unless `ARTIFACT_SKIP_INSTALL=1` is set, the runner
installs the pinned non-PyTorch GPU dependencies into that environment. The
paper machine used Python 3.12.7 and PyTorch 2.6.0+cu124. Set
`ARTIFACT_SKIP_INSTALL=1` only after both environments are populated.

The evaluated simulator, calculator, tables, and figures do not require a TeX
installation, Inkscape, or `make`. The paper sources and manuscript build tools
are intentionally not included in the reviewer archive.

## Other Modes

```bash
./artifact/run.sh validate
./artifact/run.sh dry-run --devices 0,1,2,3
./artifact/run.sh smoke
./artifact/run.sh replay
./artifact/run.sh figures
RESSPEC_GPUS=0,1,2,3 ./artifact/run.sh full
```

`validate` checks bundled assets and runs the calculator suite. `dry-run` emits
all reconstructed commands without requiring checkpoints or GPUs. `smoke` runs
the eight-prompt standalone simulator probe. `replay` starts from packaged raw
GPU results but reruns the calculator, tables, and figures. `figures`
redraws only from the repository's checked-in result tree. `full` runs all 76
paper jobs plus the secondary GPU measurements before regenerating every result.

The full sweep is approximately 500 A100-equivalent GPU-hours sequential and is
not required for the bounded review. The provided two-GPU host can run two jobs
concurrently, but its exact full-sweep time has not been characterized. GPU
power results are machine-dependent; the packaged paper values remain the
measured A100 baselines and fresh RTX 4090 values should not be compared as if
they were the same hardware.

Use `--clean` to remove a runner-owned mode directory. Full runs otherwise keep
their completed simulator jobs for resume.

## Public-Input Retraining

The code-only artifact exposes the training path from public upstream inputs:

```bash
RESSPEC_GPUS=0 ./artifact/run.sh retrain
```

This command downloads and hash-checks
[`Qwen/Qwen3-1.7B`](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e)
at revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` and
[`Salesforce/wikitext`](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1)
at revision `b08601e04326c79dfdd32d625aee71d232d685c3`, converts the
base model into the simulator format, runs the packaged 400-step noise-aware
WikiText recipe, and freezes a seed-1234 local write-noise realization. The
model is Apache-2.0 licensed; WikiText is CC BY-SA.

Outputs and a machine-readable provenance record are written under
`artifact-training/qwen3-1.7b-public/`. Use `--download-only` to fetch and
verify the public inputs without training, or `--max-steps 1` for a short
pipeline smoke test.

This is a training-provenance experiment, not the strict numerical
Results-Reproduced path. The historical paper checkpoint began from an earlier
noise-tuned intermediate, and CUDA training/noise streams vary across GPU
architectures. Therefore a newly trained checkpoint is not expected to be
byte-identical to the evaluated checkpoint and is not automatically substituted
into the paper-result gate. Exact numerical reproduction uses the evaluated
checkpoints pre-staged on `trifoliate`.

## Checkpoint Payload

`assets.json` records every required byte count and SHA-256 digest. The payload
contains 13 `.pth` files plus the frozen-noise metadata, three model configs,
and tokenizers. It must have this shape:

```text
artifact/assets/checkpoints/
  Qwen/Qwen3-0.6B/...
  Qwen/Qwen3-1.7B/...
  meta-llama/Llama-3.2-1B/...
```

The checkpoint payload is not included in the Zenodo code/data archive.
`full` mode hashes the complete pre-staged payload before GPU execution; `ae`
and `smoke` hash the exact subset needed by their selected jobs. WikiText
validation, WikiText/MT-bench/long-context prompts, simulator source,
calculator source, and saved raw measurements are bundled. `run.sh retrain`
downloads the public base model and training shards from pinned Hugging Face
revisions.

## Distribution Bundles

Create the reviewer code/data bundle, excluding the checkpoints that are
pre-staged on `trifoliate`, with:

```bash
./artifact/package.sh dist/resspec-artifact-code.tar.gz
```

The package uses an explicit allowlist: artifact code and reference results,
the simulator and calculator snapshots, figure scripts/data, and the reviewer
README. Manuscript, review, and rebuttal files are not included. The code/data
bundle can run `validate`, `figures`, `replay`, and public-input `retrain`.
Exact `ae`, `smoke`, and `full` modes use the evaluated checkpoint payload
pre-staged on `trifoliate`.

## Paper Provenance

The runner reproduces the computation that generated the paper rather than the
later relabeled metadata:

- Main WikiText acceptance and prompt-length acceptance were measured with a
  12-bit absolute verifier, then projected by the calculator to 10-bit delta
  readout with an 8-bit feedback DAC.
- Delta-on acceptance used an 8-bit delta verifier; delta-off used a 12-bit
  absolute verifier. Both were projected to the paper's 10-bit hardware points.
- Prompt-length and delta ablations originally passed measured means to the
  calculator's deterministic geometric-histogram reconstruction. Main and
  MT-bench calculations use measured histograms directly.
- Paper energy uses the frozen pre-June-18 hardware library. The current
  calculator source later added split KV-SRAM leakage accounting, so the frozen
  profile is named and checksum-verified instead of silently rolling code back.
- The standalone-draft table is reproduced with its legacy 128-attention-unit
  configuration. Main results use the selected 16-unit configuration; generated
  manifests keep this inconsistency visible.

These mappings are machine-readable in `manifest.json`, and every reconstructed
command is available through `experiments.py`.

## Packaged Components

- `src/selfspec-gpt/`: paper simulator working tree
- `src/selfspec-calculator/`: paper calculator working tree
- `experiments.py`: experiment discovery, exact command construction, and output
  validation
- `calculate.py`: raw-result to PPA/ablation/table pipeline
- `experiments/`: delta-CDF and verifier-quality measurement scripts
- `reference/`: raw results used by `replay` and for numerical comparison
- `config/`: frozen main and legacy standalone hardware profiles
- `assets.json`: external and bundled asset checksums

`src/snapshot.json` records the two artifact-only portability changes: robust
GPU power-device resolution/failure handling in the baseline script, and a
`1e-9` tolerance for one platform-sensitive calculator test. Neither changes
the simulator or calculator numerical implementation.

The seven quantitative figures are regenerated from explicit data paths in
`manifest.json`. Four complete result-table fragments are regenerated from
calculator CSVs, so figures and numerical tables remain connected to the
reproduced outputs without requiring the manuscript toolchain.
