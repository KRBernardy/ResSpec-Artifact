# Reference Results

This tree is the replay and numerical-comparison bundle. Files under `raw/` are
simulator outputs; `measurements/` contains the decode CDF and verifier-quality
probe; `clean_vs_noise/` preserves the original comparison sources and its
paper-facing CSV.

The main files retain the paper repository's later verify10 metadata for direct
comparison. `artifact/experiments.py` restores the actual historical verify12
absolute-verifier commands for a full rerun, and `artifact/calculate.py`
materializes a separate, explicit verify10 delta-readout projection before PPA
calculation. Raw reference files are never modified in place.
