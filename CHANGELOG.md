# Changelog

## [0.2.0] - 2026-12-26

- **Fixed:** `temprior evaluate` fitted its baselines on the true links of the
  outbreak being scored. Baselines are now fitted only on a separate source
  outbreak (`--source-linelist`, `--source-edges`) and skipped otherwise.
- Added `DensityRatioBaseline`, the information-matched comparator, and
  `FixedLocationBaseline`, the fixed 20-day rule.
- `evaluate` now reports the exact expectation under random tie-breaking,
  E[1/R], instead of the reciprocal of the average rank. Scores change only for
  tasks where the true parent is tied.
- Corrected the baseline and prior descriptions on the demo page.

## [0.1.0] - 2026-09-15

- Bundled analytic approximation and synthetic examples for demonstrations.
- Python API and CLI: `temprior rank`, `temprior evaluate`, and `temprior uncertainty`.
- Separate TestPyPI and PyPI workflows with Trusted Publishing.
- Release version and author checks before production publishing.
- Documentation corrected against arXiv:2606.30842v3: the headline ANDV
  comparison now carries the single-outbreak caveat and the information-matched
  comparators, the unsupported permutation p-value was removed, and the release
  status of the analysis workflow is stated.
- Initial public release: learned temporal prior with locking protocol, fair
  parametric baselines, Algorithm 1 benchmark construction, Algorithm 2 ranking
  evaluation (MRR / Top-k / NDCG), and the uncertainty layer (label categories,
  edge expansion, top-k decision instability). CLI: `temprior`.
