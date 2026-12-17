"""Monotone Platt calibration for candidate-level unsafe probability."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np


def _probability_logit(probabilities) -> np.ndarray:
    values = np.asarray(probabilities, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("probabilities must be a non-empty one-dimensional array")
    if not np.isfinite(values).all() or ((values < 0.0) | (values > 1.0)).any():
        raise ValueError("probabilities must be finite and lie in [0, 1]")
    eps = np.finfo(np.float64).eps
    values = np.clip(values, eps, 1.0 - eps)
    return np.log(values) - np.log1p(-values)


@dataclass
class MonotonePlattScaler:
    """Fit ``sigmoid(a * logit(p) + b)`` with ``a > 0`` by binary NLL."""

    slope: float = 1.0
    intercept: float = 0.0
    fitted: bool = False

    def fit(self, probabilities, targets, *, max_iter: int = 200) -> "MonotonePlattScaler":
        logits_np = _probability_logit(probabilities)
        labels_np = np.asarray(targets, dtype=np.float64)
        if labels_np.shape != logits_np.shape:
            raise ValueError("targets must have the same shape as probabilities")
        if not np.isfinite(labels_np).all() or not np.isin(labels_np, (0.0, 1.0)).all():
            raise ValueError("targets must contain only binary labels")
        if np.unique(labels_np).size != 2:
            raise ValueError("calibration requires at least one safe and one unsafe example")
        if max_iter <= 0:
            raise ValueError("max_iter must be positive")

        design = np.column_stack((logits_np, np.ones_like(logits_np)))
        parameters = np.array(
            [max(float(self.slope), 1e-8), float(self.intercept)],
            dtype=np.float64,
        )

        def objective(values: np.ndarray) -> float:
            calibrated_logits = design @ values
            return float(
                np.mean(np.logaddexp(0.0, calibrated_logits) - labels_np * calibrated_logits)
            )

        for _ in range(max_iter):
            calibrated_logits = design @ parameters
            probabilities_fit = np.empty_like(calibrated_logits)
            nonnegative = calibrated_logits >= 0
            probabilities_fit[nonnegative] = 1.0 / (
                1.0 + np.exp(-calibrated_logits[nonnegative])
            )
            exp_logits = np.exp(calibrated_logits[~nonnegative])
            probabilities_fit[~nonnegative] = exp_logits / (1.0 + exp_logits)
            gradient = design.T @ (probabilities_fit - labels_np) / len(labels_np)
            if np.linalg.norm(gradient, ord=np.inf) < 1e-10:
                break
            weights = probabilities_fit * (1.0 - probabilities_fit)
            hessian = (design.T * weights) @ design / len(labels_np)
            hessian += np.eye(2, dtype=np.float64) * 1e-10
            try:
                direction = np.linalg.solve(hessian, gradient)
            except np.linalg.LinAlgError:
                direction = np.linalg.lstsq(hessian, gradient, rcond=None)[0]

            old_objective = objective(parameters)
            step_size = 1.0
            accepted = False
            for _ in range(40):
                candidate = parameters - step_size * direction
                if candidate[0] <= 1e-8:
                    step_size *= 0.5
                    continue
                if objective(candidate) <= old_objective - 1e-4 * step_size * float(
                    gradient @ direction
                ):
                    parameters = candidate
                    accepted = True
                    break
                step_size *= 0.5
            if not accepted or np.linalg.norm(step_size * direction) < 1e-10:
                break

        slope, bias = map(float, parameters)
        if not np.isfinite([slope, bias]).all() or slope <= 0.0:
            raise RuntimeError("Platt optimization did not produce finite parameters")
        self.slope = slope
        self.intercept = bias
        self.fitted = True
        return self

    def predict_proba(self, probabilities) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("call fit() before predict_proba()")
        logits = self.slope * _probability_logit(probabilities) + self.intercept
        positive = np.empty_like(logits)
        nonnegative = logits >= 0
        positive[nonnegative] = 1.0 / (1.0 + np.exp(-logits[nonnegative]))
        exp_logits = np.exp(logits[~nonnegative])
        positive[~nonnegative] = exp_logits / (1.0 + exp_logits)
        return positive

    def state_dict(self) -> dict:
        if not self.fitted:
            raise RuntimeError("cannot serialize an unfitted calibrator")
        return {
            "schema": "tracevla.monotone_platt.v1",
            "slope": self.slope,
            "intercept": self.intercept,
        }

    @classmethod
    def from_state_dict(cls, state: Mapping[str, object]) -> "MonotonePlattScaler":
        if state.get("schema") != "tracevla.monotone_platt.v1":
            raise ValueError("unsupported Platt calibrator schema")
        slope = float(state["slope"])
        intercept = float(state["intercept"])
        if not np.isfinite([slope, intercept]).all() or slope <= 0.0:
            raise ValueError("invalid monotone Platt parameters")
        return cls(slope=slope, intercept=intercept, fitted=True)
