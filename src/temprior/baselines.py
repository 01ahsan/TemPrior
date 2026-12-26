"""Source-trained baselines and comparators.

Every method here must be fit on *source* data only, never on the outbreak being
scored, matching the comparison protocol in the paper. They all expose ``score(dt)`` so
they are drop-in interchangeable with :class:`TemporalPrior` in evaluation.

- Gaussian: normal density fit to all source gaps.
- KDE: Gaussian KDE (Scott's rule) fit to all source gaps.
- Gamma: gamma MLE on positive-only source gaps; 0 for dt <= 0.
- Lognormal: lognormal MLE on positive-only source gaps; 0 for dt <= 0.

Those four see true parent-child gaps only, while the learned prior also sees the
non-parent candidates. Two comparators make the comparison like for like:

- DensityRatio: log ratio of a Gaussian fit to parent gaps and a Gaussian fit to
  non-parent gaps (the paper's information-matched comparator).
- FixedLocation: ``-|dt - 20|``, with nothing fitted.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy import stats


class GaussianBaseline:
    name = "Gaussian"

    def fit(self, gaps: Sequence[float]) -> "GaussianBaseline":
        g = np.asarray(gaps, float)
        self.mu, self.sd = float(g.mean()), float(g.std(ddof=1) or 1.0)
        return self

    def score(self, dt: Sequence[float]) -> np.ndarray:
        return stats.norm.pdf(np.asarray(dt, float), self.mu, self.sd)


class KDEBaseline:
    name = "KDE"

    def fit(self, gaps: Sequence[float]) -> "KDEBaseline":
        self.kde = stats.gaussian_kde(np.asarray(gaps, float))  # Scott's rule
        return self

    def score(self, dt: Sequence[float]) -> np.ndarray:
        return self.kde(np.asarray(dt, float))


class GammaBaseline:
    name = "Gamma"

    def fit(self, gaps: Sequence[float]) -> "GammaBaseline":
        pos = np.asarray(gaps, float)
        pos = pos[pos > 0]
        self.params = stats.gamma.fit(pos, floc=0)
        return self

    def score(self, dt: Sequence[float]) -> np.ndarray:
        dt = np.asarray(dt, float)
        s = stats.gamma.pdf(dt, *self.params)
        return np.where(dt > 0, s, 0.0)


class LognormalBaseline:
    name = "Lognormal"

    def fit(self, gaps: Sequence[float]) -> "LognormalBaseline":
        pos = np.asarray(gaps, float)
        pos = pos[pos > 0]
        self.params = stats.lognorm.fit(pos, floc=0)
        return self

    def score(self, dt: Sequence[float]) -> np.ndarray:
        dt = np.asarray(dt, float)
        s = stats.lognorm.pdf(dt, *self.params)
        return np.where(dt > 0, s, 0.0)


class DensityRatioBaseline:
    """Two-Gaussian log density ratio: parent gaps against non-parent gaps."""

    name = "DensityRatio"

    def fit(self, parent_gaps: Sequence[float], nonparent_gaps: Sequence[float]) -> "DensityRatioBaseline":
        pos = np.asarray(parent_gaps, float)
        neg = np.asarray(nonparent_gaps, float)
        if len(pos) < 2 or len(neg) < 2:
            raise ValueError("DensityRatio needs at least two parent and two non-parent gaps.")
        self.mu_pos, self.sd_pos = float(pos.mean()), float(pos.std(ddof=1) or 1.0)
        self.mu_neg, self.sd_neg = float(neg.mean()), float(neg.std(ddof=1) or 1.0)
        return self

    def score(self, dt: Sequence[float]) -> np.ndarray:
        dt = np.asarray(dt, float)
        return stats.norm.logpdf(dt, self.mu_pos, self.sd_pos) - stats.norm.logpdf(dt, self.mu_neg, self.sd_neg)


class FixedLocationBaseline:
    """Prefer candidates whose gap is closest to a fixed day. Nothing is fitted."""

    name = "FixedLocation"

    def __init__(self, location: float = 20.0):
        self.location = float(location)

    def score(self, dt: Sequence[float]) -> np.ndarray:
        return -np.abs(np.asarray(dt, float) - self.location)


ALL_BASELINES = (GaussianBaseline, KDEBaseline, GammaBaseline, LognormalBaseline)


def fit_baselines(
    source_gaps: Sequence[float], nonparent_gaps: Sequence[float] | None = None
) -> dict[str, object]:
    """Fit every baseline on source data; return name -> fitted scorer.

    ``source_gaps`` are true parent-child gaps. If ``nonparent_gaps`` is also
    given, the information-matched :class:`DensityRatioBaseline` is included.
    Do not pass gaps from the outbreak you are about to evaluate.
    """
    fitted: dict[str, object] = {b.name: b().fit(source_gaps) for b in ALL_BASELINES}
    if nonparent_gaps is not None:
        fitted[DensityRatioBaseline.name] = DensityRatioBaseline().fit(source_gaps, nonparent_gaps)
    return fitted
