"""Quadratic weighted kappa (QWK) metric and prediction helpers."""

import numpy as np
from sklearn.metrics import cohen_kappa_score

from . import config


def qwk_score(y_true, y_pred) -> float:
    """Quadratic weighted kappa between two integer label arrays."""
    return float(cohen_kappa_score(y_true, y_pred, weights="quadratic"))


def to_scores(x: np.ndarray) -> np.ndarray:
    """Continuous predictions -> integer scores in [1, 6] (simple rounding)."""
    return np.clip(np.round(x), config.SCORE_MIN, config.SCORE_MAX).astype(int)


class OptimizedRounder:
    """Threshold-based rounding of continuous predictions (Nelder-Mead).

    Fit thresholds t_i (boundary between score i and i+1) on OOF predictions to
    maximise QWK. Used to counter the bias of plain rounding towards the
    majority class.
    """

    def __init__(self) -> None:
        self.thresholds = None

    def _kappa(self, thresholds, y_true, y_pred):
        return -qwk_score(y_true, self.apply(y_pred, thresholds))

    def fit(self, y_true: np.ndarray, y_pred: np.ndarray):
        from scipy.optimize import minimize

        # initialise thresholds at midpoints between consecutive scores
        init = np.arange(config.SCORE_MIN + 0.5, config.SCORE_MAX, 1.0)
        res = minimize(
            self._kappa,
            init,
            args=(y_true, y_pred),
            method="Nelder-Mead",
        )
        self.thresholds = res.x

    def apply(self, y_pred: np.ndarray, thresholds=None) -> np.ndarray:
        thresholds = thresholds if thresholds is not None else self.thresholds
        return np.digitize(y_pred, thresholds).astype(int) + 1
