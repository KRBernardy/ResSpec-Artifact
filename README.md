# ResSpec

ResSpec is the paper and evaluation workspace for self-speculative decoding via
in-situ drafting on residual ReRAM CIM.

## Artifact Evaluation

The artifact packages the paper simulator and calculator working trees, all
experiment and figure scripts, prompt/data inputs, frozen hardware profiles,
and checksum manifests. Artifact-only portability changes are recorded in
`artifact/src/snapshot.json`. The reviewer entry point is:

```bash
./artifact/run.sh
```

The default is the bounded AE profile: it validates the bundle, reruns the
headline Qwen3-1.7B simulator sweep, checks the fresh distribution, and rebuilds
the PPA results, all seven quantitative figures, four result tables, and the
machine-readable result report. `./artifact/run.sh full` remains the resumable 76-job from-scratch run;
`./artifact/run.sh replay` is the CPU-only post-processing path. See
[`artifact/README.md`](artifact/README.md) for the pre-staged checkpoint layout,
RTX 4090 prerequisites, runtime, shorter modes, and historical projection
provenance.

The AE appendix is in `paper/artifact_appendix.tex`. The manuscript build is a
separate author workflow and is intentionally not part of the reviewer archive.

Maintainers can create a code/data reviewer bundle with
`./artifact/package.sh dist/resspec-artifact-code.tar.gz`, or a single bundle
including the checkpoint payload with
`ARTIFACT_INCLUDE_CHECKPOINTS=1 ./artifact/package.sh dist/resspec-artifact-full.tar.gz`.
