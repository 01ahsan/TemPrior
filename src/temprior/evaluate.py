"""Algorithm 2 (Phase 2) - zero-shot ranking evaluation.

Given any scorer exposing ``score(gaps) -> array`` and a benchmark of
:class:`~temprior.benchmark.RankTask`, compute MRR, Top-k accuracy,
NDCG, and mean true-parent rank. Ties are handled by exact expectation: every
metric is averaged over the positions the true parent could take if ties were
broken at random. This is the expected reciprocal rank, E[1/R], in the paper.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .benchmark import RankTask


@dataclass
class EvalResult:
    mrr: float
    top1: float
    top3: float
    top5: float
    ndcg: float
    mean_rank: float
    n_tasks: int
    ranks: list  # per-task expected rank of the true parent (1-indexed)

    def as_dict(self) -> dict:
        return {
            "MRR": round(self.mrr, 4),
            "Top-1": round(self.top1, 4),
            "Top-3": round(self.top3, 4),
            "Top-5": round(self.top5, 4),
            "NDCG": round(self.ndcg, 4),
            "MeanRank": round(self.mean_rank, 3),
            "n_tasks": self.n_tasks,
        }


def _possible_ranks(scores: np.ndarray, true_idx: int) -> np.ndarray:
    """Every rank (1-indexed) the true parent can take when ties are broken at random."""
    s_true = scores[true_idx]
    greater = int(np.sum(scores > s_true))
    equal = int(np.sum(scores == s_true))  # includes the true one
    return np.arange(greater + 1, greater + equal + 1, dtype=float)


def evaluate(scorer, benchmark: list[RankTask]) -> EvalResult:
    possible: list[np.ndarray] = []
    for task in benchmark:
        gaps = np.asarray(task.gaps, float)
        scores = np.asarray(scorer.score(gaps), float)
        true_idx = task.candidates.index(task.true_parent)
        possible.append(_possible_ranks(scores, true_idx))

    def expected(metric) -> float:
        return float(np.mean([np.mean(metric(r)) for r in possible]))

    return EvalResult(
        mrr=expected(lambda r: 1.0 / r),
        top1=expected(lambda r: r <= 1),
        top3=expected(lambda r: r <= 3),
        top5=expected(lambda r: r <= 5),
        ndcg=expected(lambda r: 1.0 / np.log2(r + 1.0)),
        mean_rank=expected(lambda r: r),
        n_tasks=len(possible),
        ranks=[float(np.mean(r)) for r in possible],
    )


def rank_candidates(scorer, gaps, candidates) -> list[tuple]:
    """Return ``[(candidate, score, rank), ...]`` sorted best-first for one task."""
    scores = np.asarray(scorer.score(np.asarray(gaps, float)), float)
    order = np.argsort(-scores, kind="mergesort")
    out = []
    for rank, idx in enumerate(order, start=1):
        out.append((candidates[idx], float(scores[idx]), rank))
    return out
