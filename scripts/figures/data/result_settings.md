# Result Settings

The canonical verify path for the refreshed result artifacts is a 10-bit verify
ADC with verify delta readout enabled and an 8-bit verify delta DAC. This applies
to both the current workload bucket and the MT-bench bucket.

Some upstream simulator artifacts were produced with stale names or metadata
that said `verify12`, `verifyadc8`, or `verify_delta_readout=false`. Those
labels should be read as stale bookkeeping for the refreshed results. The local
copied artifacts under `current_workload_ppa_L64_T32` and
`delta_vs_no-delta` have been normalized to `verify10`, and the no-delta
ablation now uses explicit `nodelta_draftadc*_verifyadc10` filenames instead
of the historical `_12_` shorthand.

The MT-bench `verifyadc8` artifacts are discarded for the refreshed paper
results. The active MT-bench bucket uses the `verifyadc10` delta-readout runs.
