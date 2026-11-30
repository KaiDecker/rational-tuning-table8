# Data and third-party materials

The archived results contain the reproduction team's aggregate cost and error curves, optimizer traces, training-row indices, aggregate per-model test endpoints, and logs with local paths redacted. They also contain an aggregate audit of the author's stored curves. All benchmark/cascade outcomes are included, including every result favoring Rational Tuning.

- `work/table8/` contains the six benchmarks and 156 original comparisons.
- `work/table8-robustness/seed-2027/`, `seed-2028/` and `seed-2029/` contain all 312 follow-up comparisons with per-seed logs and audits.
- `work/table8_alignment_audit.json` and the per-seed audits record SHA-256 hashes for upstream prediction inputs and the selected class counts.
- `MANIFEST.sha256` lists hashes for the reproduction artifact.

The authors' repository has no redistribution license in the pinned tree. Niagara declares a BSD classifier without a license text in its pinned tree. The public archive therefore contains the reproduction team's code and derived aggregate results. The author implementation, raw examples, prompts, predictions, per-example calibrated matrices and cached model files are fetched or regenerated locally for full replay. Each upstream component retains its own terms. [Author repository at fixed commit](https://github.com/mzelling/rational-llm-cascades/tree/0d9c8610de48960420ec2352855555a8c1e2c52f) · [Niagara at fixed commit](https://github.com/mzelling/niagara/tree/8f7299a5aa9e4af44feaf780356b24c304011abc)
