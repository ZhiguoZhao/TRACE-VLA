"""Selected-trajectory conformal calibration for TRACE-VLA.

Adapted from the Apache-2.0 OpenDriveVLA research implementation and exposed
as a framework-light selected-trajectory calibration module.

The candidate-selection rule is part of the fitted predictor.  Calibration
therefore operates on the trajectory that was already selected without access
to the ground truth; it must never choose the closest candidate retrospectively.

For selected trajectory ``tau_hat`` and selected-branch uncertainty ``U``, the
normalized score is

    s = d(tau_hat, tau_gt) / (1 + gamma * U).

The split-conformal quantile is the exact finite-sample order statistic, and the
test-time radius is ``q_hat * (1 + gamma * U)``.
"""

import hashlib
import json
from math import ceil
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

import numpy as np


SUPPORTED_TRAJECTORY_METRICS = ("ade", "fde", "max")
SUPPORTED_CORRIDOR_MODES = ("marginal", "joint")


def canonical_method_config_json(method_config: Mapping[str, Any]) -> str:
    """Return a stable JSON encoding for a fixed conformal predictor.

    Conformal validity applies to one predictor, including its candidate
    generation and selection rule.  Keeping this representation in ordinary
    JSON (rather than a pickled Python object) makes artifacts deterministic,
    inspectable, and safe to load.
    """

    if not isinstance(method_config, Mapping):
        raise ValueError("method_config must be a JSON object")
    try:
        encoded = json.dumps(
            method_config,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"method_config must contain only finite JSON values: {exc}") from exc
    decoded = json.loads(encoded)
    if not isinstance(decoded, dict):
        raise ValueError("method_config must encode a JSON object")
    return encoded


def method_config_digest(method_config: Mapping[str, Any]) -> str:
    """SHA-256 identifier for the canonical fixed-predictor configuration."""

    return hashlib.sha256(
        canonical_method_config_json(method_config).encode("utf-8")
    ).hexdigest()


def parse_method_config_json(encoded: Union[str, bytes, np.ndarray]) -> Dict[str, Any]:
    """Decode and canonicalize a method config stored in an ``npz`` artifact."""

    if isinstance(encoded, np.ndarray):
        if encoded.ndim != 0:
            raise ValueError("stored method_config_json must be a scalar string")
        encoded = encoded.item()
    if isinstance(encoded, bytes):
        encoded = encoded.decode("utf-8")
    if not isinstance(encoded, str):
        raise ValueError("stored method_config_json must be a string")
    try:
        value = json.loads(encoded)
    except json.JSONDecodeError as exc:
        raise ValueError("stored method_config_json is not valid JSON") from exc
    canonical_method_config_json(value)
    return value


def assert_method_config_matches(
    expected: Mapping[str, Any],
    actual: Mapping[str, Any],
    *,
    context: str = "conformal predictor",
) -> None:
    """Fail closed when calibration and test predictors are not identical."""

    expected_json = canonical_method_config_json(expected)
    actual_json = canonical_method_config_json(actual)
    if expected_json == actual_json:
        return
    expected_digest = hashlib.sha256(expected_json.encode("utf-8")).hexdigest()
    actual_digest = hashlib.sha256(actual_json.encode("utf-8")).hexdigest()
    raise ValueError(
        f"{context} method_config mismatch: expected sha256={expected_digest}, "
        f"got sha256={actual_digest}. Re-run inference and calibration with the "
        "same checkpoint and candidate-selection configuration."
    )


def _as_trajectory(trajectory, name: str) -> np.ndarray:
    """Validate and return one selected ``(T, 2)`` trajectory."""
    array = np.asarray(trajectory, dtype=float)
    if array.ndim != 2 or array.shape[1] != 2 or array.shape[0] == 0:
        raise ValueError(
            f"{name} must be one non-empty selected trajectory with shape (T, 2); "
            f"got {array.shape}. Candidate lists are not valid conformal inputs."
        )
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _paired_trajectories(selected_trajectory, traj_gt) -> tuple[np.ndarray, np.ndarray]:
    selected = _as_trajectory(selected_trajectory, "selected_trajectory")
    gt = _as_trajectory(traj_gt, "traj_gt")
    if selected.shape != gt.shape:
        raise ValueError(
            "selected_trajectory and traj_gt must have the same shape; "
            f"got {selected.shape} and {gt.shape}"
        )
    return selected, gt


def uncertainty_scale(uncertainty: float, gamma: float) -> float:
    """Return ``rho(x) = 1 + gamma * U`` after validating fixed inputs."""
    uncertainty = float(uncertainty)
    gamma = float(gamma)
    if not np.isfinite(uncertainty) or uncertainty < 0.0:
        raise ValueError("uncertainty must be a finite non-negative scalar")
    if not np.isfinite(gamma) or gamma < 0.0:
        raise ValueError("gamma must be a finite non-negative scalar")
    return 1.0 + gamma * uncertainty


def waypoint_errors(selected_trajectory, traj_gt) -> np.ndarray:
    """Euclidean waypoint errors for one already-selected trajectory."""
    selected, gt = _paired_trajectories(selected_trajectory, traj_gt)
    return np.linalg.norm(selected - gt, axis=1)


def trajectory_distance(
    traj_pred: np.ndarray,
    traj_gt: np.ndarray,
    metric: str = "ade",
) -> float:
    """ADE, FDE, or maximum waypoint error for one selected trajectory."""
    errors = waypoint_errors(traj_pred, traj_gt)
    if metric == "ade":
        return float(np.mean(errors))
    if metric == "fde":
        return float(errors[-1])
    if metric == "max":
        return float(np.max(errors))
    raise ValueError(
        f"Unknown metric: {metric}. Expected one of {SUPPORTED_TRAJECTORY_METRICS}."
    )


def compute_selected_nonconformity_score(
    selected_trajectory,
    traj_gt,
    metric: str = "ade",
    uncertainty: float = 0.0,
    gamma: float = 0.0,
) -> float:
    """Compute ``d(selected, gt) / (1 + gamma * uncertainty)``.

    ``selected_trajectory`` must be a single ``(T, 2)`` trajectory selected by
    the model without using ``traj_gt``.  Passing a ``(K, T, 2)`` candidate list
    raises instead of silently performing oracle minimum-distance selection.
    """
    distance = trajectory_distance(selected_trajectory, traj_gt, metric)
    return distance / uncertainty_scale(uncertainty, gamma)


def compute_nonconformity_score(
    selected_trajectory,
    traj_gt,
    metric: str = "ade",
    uncertainty: float = 0.0,
    gamma: float = 0.0,
) -> float:
    """Backward-compatible name for selected-trajectory nonconformity.

    Unlike the historical implementation, this function deliberately rejects
    candidate lists and never minimizes over candidates.
    """
    return compute_selected_nonconformity_score(
        selected_trajectory,
        traj_gt,
        metric=metric,
        uncertainty=uncertainty,
        gamma=gamma,
    )


def compute_waypoint_nonconformity_scores(
    selected_trajectory,
    traj_gt,
    uncertainty: float = 0.0,
    gamma: float = 0.0,
) -> np.ndarray:
    """Return normalized waypoint errors for corridor calibration."""
    return waypoint_errors(selected_trajectory, traj_gt) / uncertainty_scale(
        uncertainty, gamma
    )


def conformal_order_statistic(nonconformity_scores, alpha: float):
    """Return the exact split-conformal order statistic without interpolation.

    The first axis indexes calibration examples.  A one-dimensional input
    returns a scalar.  A two-dimensional ``(n, T)`` input returns the marginal
    order statistic independently for each future step.
    """
    alpha = float(alpha)
    if not np.isfinite(alpha) or not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be strictly between 0 and 1")

    scores = np.asarray(nonconformity_scores, dtype=float)
    if scores.ndim not in (1, 2) or scores.shape[0] == 0:
        raise ValueError("nonconformity_scores must have shape (n,) or (n, T), n > 0")
    if scores.ndim == 2 and scores.shape[1] == 0:
        raise ValueError("nonconformity_scores must contain at least one future step")
    if not np.all(np.isfinite(scores)):
        raise ValueError("nonconformity_scores must contain only finite values")
    if np.any(scores < 0.0):
        raise ValueError("nonconformity_scores must be non-negative")

    n = scores.shape[0]
    rank = min(n, ceil((n + 1) * (1.0 - alpha)))
    ordered = np.sort(scores, axis=0)
    quantile = ordered[rank - 1]
    if scores.ndim == 1:
        return float(quantile)
    return quantile


def _validate_parallel_data(
    selected_trajectories: Sequence,
    gt_trajectories: Sequence,
    uncertainties: Optional[Sequence[float]] = None,
) -> None:
    n = len(selected_trajectories)
    if n == 0:
        raise ValueError("calibration data must not be empty")
    if len(gt_trajectories) != n:
        raise ValueError("selected and ground-truth trajectory counts must match")
    if uncertainties is not None and len(uncertainties) != n:
        raise ValueError("trajectory and uncertainty counts must match")


class ConformalTrajectoryCalibrator:
    """Fixed-radius split conformal calibration around selected trajectories."""

    def __init__(self, alpha: float = 0.1, metric: str = "ade"):
        if metric not in SUPPORTED_TRAJECTORY_METRICS:
            raise ValueError(
                f"metric must be one of {SUPPORTED_TRAJECTORY_METRICS}; got {metric}"
            )
        # Validate alpha now, while still computing the quantile only at calibrate().
        if not np.isfinite(float(alpha)) or not 0.0 < float(alpha) < 1.0:
            raise ValueError("alpha must be strictly between 0 and 1")
        self.alpha = float(alpha)
        self.metric = metric
        self.q_hat: Optional[float] = None
        self.calibration_scores: Optional[np.ndarray] = None

    def calibrate(self, nonconformity_scores: np.ndarray) -> float:
        """Calibrate from scalar scores using the exact finite-sample rank."""
        scores = np.asarray(nonconformity_scores, dtype=float)
        if scores.ndim != 1:
            raise ValueError("trajectory nonconformity_scores must have shape (n,)")
        self.q_hat = conformal_order_statistic(scores, self.alpha)
        self.calibration_scores = np.sort(scores)
        return self.q_hat

    def calibrate_from_selected(
        self,
        selected_trajectories: Sequence,
        gt_trajectories: Sequence,
    ) -> float:
        """Calibrate from trajectories selected without access to GT."""
        _validate_parallel_data(selected_trajectories, gt_trajectories)
        scores = [
            compute_selected_nonconformity_score(selected, gt, metric=self.metric)
            for selected, gt in zip(selected_trajectories, gt_trajectories)
        ]
        return self.calibrate(np.asarray(scores))

    def calibrate_from_data(
        self,
        all_selected_trajs: Sequence,
        all_gt_trajs: Sequence,
    ) -> float:
        """Legacy method name; inputs are selected trajectories, not candidates."""
        return self.calibrate_from_selected(all_selected_trajs, all_gt_trajs)

    def get_prediction_radius(self) -> float:
        if self.q_hat is None:
            raise RuntimeError("Must call calibrate() first")
        return self.q_hat

    def check_coverage(self, selected_trajectory, traj_gt) -> bool:
        """Check containment around the already-selected trajectory."""
        score = compute_selected_nonconformity_score(
            selected_trajectory, traj_gt, metric=self.metric
        )
        return score <= self.get_prediction_radius()


class AdaptiveConformalCalibrator:
    """Uncertainty-scaled split conformal calibration around the selection.

    Calibration consumes normalized selected-trajectory scores and test-time
    radii are expanded by the same ``1 + gamma * U`` factor.
    """

    def __init__(
        self,
        alpha: float = 0.1,
        gamma: float = 1.0,
        eta: float = 0.01,
        metric: str = "ade",
    ):
        if metric not in SUPPORTED_TRAJECTORY_METRICS:
            raise ValueError(
                f"metric must be one of {SUPPORTED_TRAJECTORY_METRICS}; got {metric}"
            )
        if not np.isfinite(float(alpha)) or not 0.0 < float(alpha) < 1.0:
            raise ValueError("alpha must be strictly between 0 and 1")
        uncertainty_scale(0.0, gamma)
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.eta = float(eta)
        self.metric = metric
        self.q_base: Optional[float] = None
        self.calibration_scores: Optional[np.ndarray] = None
        self._online_q: Optional[float] = None

    def calibrate(self, nonconformity_scores: np.ndarray) -> float:
        """Calibrate from scores already normalized by selected uncertainty."""
        scores = np.asarray(nonconformity_scores, dtype=float)
        if scores.ndim != 1:
            raise ValueError("trajectory nonconformity_scores must have shape (n,)")
        self.q_base = conformal_order_statistic(scores, self.alpha)
        self.calibration_scores = np.sort(scores)
        self._online_q = self.q_base
        return self.q_base

    def calibrate_from_selected(
        self,
        selected_trajectories: Sequence,
        gt_trajectories: Sequence,
        uncertainties: Sequence[float],
    ) -> float:
        """Calibrate normalized scores for pre-selected trajectories."""
        _validate_parallel_data(selected_trajectories, gt_trajectories, uncertainties)
        scores = [
            compute_selected_nonconformity_score(
                selected,
                gt,
                metric=self.metric,
                uncertainty=uncertainty,
                gamma=self.gamma,
            )
            for selected, gt, uncertainty in zip(
                selected_trajectories, gt_trajectories, uncertainties
            )
        ]
        return self.calibrate(np.asarray(scores))

    def calibrate_from_data(
        self,
        all_selected_trajs: Sequence,
        all_gt_trajs: Sequence,
        all_uncertainties: Optional[Sequence[float]] = None,
    ) -> float:
        """Legacy name requiring the uncertainties used by the selection."""
        if all_uncertainties is None:
            raise ValueError(
                "all_uncertainties is required: adaptive calibration must normalize "
                "each selected-trajectory error by 1 + gamma * U"
            )
        return self.calibrate_from_selected(
            all_selected_trajs, all_gt_trajs, all_uncertainties
        )

    def get_adaptive_radius(self, uncertainty: float) -> float:
        """Return ``q_hat * (1 + gamma * uncertainty)`` for a test input."""
        if self._online_q is None:
            raise RuntimeError("Must call calibrate() first")
        return self._online_q * uncertainty_scale(uncertainty, self.gamma)

    def check_coverage(
        self,
        selected_trajectory,
        traj_gt,
        uncertainty: float = 0.0,
    ) -> bool:
        """Check selected-trajectory error against its adaptive radius."""
        distance = trajectory_distance(selected_trajectory, traj_gt, self.metric)
        return distance <= self.get_adaptive_radius(uncertainty)

    def online_update(self, error: bool):
        """Optionally update the normalized radius for sequential evaluation."""
        if self._online_q is None:
            raise RuntimeError("Must call calibrate() first")
        err_val = 1.0 if error else 0.0
        # This state is the radius quantile itself (not an ACI alpha level): a
        # miss must enlarge it, while sustained coverage may shrink it.
        self._online_q = self._online_q + self.eta * (err_val - self.alpha)
        self._online_q = max(self._online_q, 0.01)


class ConformalTrajectoryCorridorCalibrator:
    """Time-indexed conformal corridor around an already-selected trajectory.

    ``mode='marginal'`` calibrates each future step separately and therefore
    provides per-step marginal coverage only. ``mode='joint'`` calibrates the
    maximum normalized waypoint error and provides simultaneous whole-horizon
    coverage under the usual split-conformal exchangeability assumptions.
    """

    def __init__(
        self,
        alpha: float = 0.1,
        gamma: float = 1.0,
        mode: str = "marginal",
    ):
        if mode not in SUPPORTED_CORRIDOR_MODES:
            raise ValueError(
                f"mode must be one of {SUPPORTED_CORRIDOR_MODES}; got {mode}"
            )
        if not np.isfinite(float(alpha)) or not 0.0 < float(alpha) < 1.0:
            raise ValueError("alpha must be strictly between 0 and 1")
        uncertainty_scale(0.0, gamma)
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.mode = mode
        self.q_hat: Optional[Union[float, np.ndarray]] = None
        self.calibration_scores: Optional[np.ndarray] = None
        self.horizon: Optional[int] = None

    def calibrate(self, waypoint_nonconformity_scores: np.ndarray):
        """Calibrate from an ``(n, T)`` matrix of normalized waypoint errors."""
        scores = np.asarray(waypoint_nonconformity_scores, dtype=float)
        if scores.ndim != 2 or scores.shape[0] == 0 or scores.shape[1] == 0:
            raise ValueError("waypoint_nonconformity_scores must have shape (n, T)")
        if not np.all(np.isfinite(scores)):
            raise ValueError("waypoint_nonconformity_scores must be finite")
        if np.any(scores < 0.0):
            raise ValueError("waypoint_nonconformity_scores must be non-negative")
        self.calibration_scores = scores.copy()
        self.horizon = scores.shape[1]
        if self.mode == "joint":
            self.q_hat = conformal_order_statistic(np.max(scores, axis=1), self.alpha)
        else:
            self.q_hat = conformal_order_statistic(scores, self.alpha)
        return self.q_hat

    def restore_quantile(self, q_hat, horizon: int):
        """Restore a validated fitted corridor from a safe ``npz`` artifact."""

        if not isinstance(horizon, (int, np.integer)) or int(horizon) <= 0:
            raise ValueError("corridor horizon must be a positive integer")
        horizon = int(horizon)
        quantile = np.asarray(q_hat, dtype=float)
        if self.mode == "joint":
            if quantile.ndim != 0:
                raise ValueError("joint corridor quantile must be scalar")
            restored = float(quantile)
            if not np.isfinite(restored) or restored < 0.0:
                raise ValueError("joint corridor quantile must be finite and non-negative")
        else:
            if quantile.shape != (horizon,):
                raise ValueError(
                    "marginal corridor quantile must have shape "
                    f"({horizon},), got {quantile.shape}"
                )
            if not np.all(np.isfinite(quantile)) or np.any(quantile < 0.0):
                raise ValueError(
                    "marginal corridor quantiles must be finite and non-negative"
                )
            restored = quantile.copy()
        self.q_hat = restored
        self.horizon = horizon
        self.calibration_scores = None
        return self.q_hat

    def calibrate_from_selected(
        self,
        selected_trajectories: Sequence,
        gt_trajectories: Sequence,
        uncertainties: Sequence[float],
    ):
        _validate_parallel_data(selected_trajectories, gt_trajectories, uncertainties)
        scores = [
            compute_waypoint_nonconformity_scores(
                selected,
                gt,
                uncertainty=uncertainty,
                gamma=self.gamma,
            )
            for selected, gt, uncertainty in zip(
                selected_trajectories, gt_trajectories, uncertainties
            )
        ]
        horizons = {len(score) for score in scores}
        if len(horizons) != 1:
            raise ValueError("all corridor calibration trajectories need the same horizon")
        return self.calibrate(np.stack(scores))

    def get_prediction_radii(self, uncertainty: float):
        """Return scalar joint radius or vector of marginal per-step radii."""
        if self.q_hat is None:
            raise RuntimeError("Must call calibrate() first")
        return self.q_hat * uncertainty_scale(uncertainty, self.gamma)

    def check_waypoint_coverage(
        self,
        selected_trajectory,
        traj_gt,
        uncertainty: float = 0.0,
    ) -> np.ndarray:
        """Return a boolean containment indicator for every future step."""
        errors = waypoint_errors(selected_trajectory, traj_gt)
        if self.horizon is not None and len(errors) != self.horizon:
            raise ValueError(
                f"test horizon {len(errors)} does not match calibration horizon {self.horizon}"
            )
        return errors <= self.get_prediction_radii(uncertainty)

    def check_coverage(
        self,
        selected_trajectory,
        traj_gt,
        uncertainty: float = 0.0,
    ) -> bool:
        """Return observed simultaneous containment (guaranteed only in joint mode)."""
        return bool(
            np.all(
                self.check_waypoint_coverage(
                    selected_trajectory, traj_gt, uncertainty=uncertainty
                )
            )
        )


def evaluate_conformal_coverage(
    calibrator,
    test_selected_trajs: Sequence,
    test_gt_trajs: Sequence,
    test_uncertainties: Optional[Sequence[float]] = None,
    online_update: bool = False,
) -> Dict[str, float]:
    """Evaluate scalar selected-trajectory conformal coverage."""
    _validate_parallel_data(test_selected_trajs, test_gt_trajs)
    if isinstance(calibrator, AdaptiveConformalCalibrator):
        if test_uncertainties is None:
            raise ValueError("test_uncertainties is required for adaptive coverage")
        if len(test_uncertainties) != len(test_selected_trajs):
            raise ValueError("test trajectory and uncertainty counts must match")

    covered = 0
    radii: List[float] = []
    for i, (selected, gt) in enumerate(zip(test_selected_trajs, test_gt_trajs)):
        if isinstance(calibrator, AdaptiveConformalCalibrator):
            uncertainty = test_uncertainties[i]
            is_covered = calibrator.check_coverage(
                selected, gt, uncertainty=uncertainty
            )
            radii.append(calibrator.get_adaptive_radius(uncertainty))
        else:
            is_covered = calibrator.check_coverage(selected, gt)
            radii.append(calibrator.get_prediction_radius())

        covered += int(is_covered)
        if online_update and isinstance(calibrator, AdaptiveConformalCalibrator):
            calibrator.online_update(not is_covered)

    n = len(test_gt_trajs)
    return {
        "empirical_coverage": covered / n,
        "target_coverage": 1 - calibrator.alpha,
        "mean_radius": float(np.mean(radii)),
        "std_radius": float(np.std(radii)),
    }


def evaluate_corridor_coverage(
    calibrator: ConformalTrajectoryCorridorCalibrator,
    test_selected_trajs: Sequence,
    test_gt_trajs: Sequence,
    test_uncertainties: Sequence[float],
) -> Dict[str, Union[float, np.ndarray]]:
    """Report marginal per-step and observed simultaneous corridor coverage."""
    _validate_parallel_data(test_selected_trajs, test_gt_trajs, test_uncertainties)
    masks = np.stack(
        [
            calibrator.check_waypoint_coverage(selected, gt, uncertainty)
            for selected, gt, uncertainty in zip(
                test_selected_trajs, test_gt_trajs, test_uncertainties
            )
        ]
    )
    radii = np.stack(
        [
            np.broadcast_to(
                calibrator.get_prediction_radii(uncertainty), masks.shape[1]
            )
            for uncertainty in test_uncertainties
        ]
    )
    return {
        "per_step_coverage": np.mean(masks, axis=0),
        "simultaneous_coverage": float(np.mean(np.all(masks, axis=1))),
        "target_coverage": 1 - calibrator.alpha,
        "mean_radius": float(np.mean(radii)),
    }


def compute_ece_trajectory(
    all_uncertainties: np.ndarray,
    all_errors: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Expected Calibration Error for trajectory uncertainty."""
    uncertainties = np.asarray(all_uncertainties, dtype=float)
    errors = np.asarray(all_errors, dtype=float)
    if uncertainties.ndim != 1 or errors.ndim != 1:
        raise ValueError("all_uncertainties and all_errors must be one-dimensional")
    if len(uncertainties) == 0 or len(uncertainties) != len(errors):
        raise ValueError("uncertainties and errors must have the same non-zero length")
    if not np.all(np.isfinite(uncertainties)) or not np.all(np.isfinite(errors)):
        raise ValueError("uncertainties and errors must contain only finite values")
    if np.any((uncertainties < 0.0) | (uncertainties > 1.0)):
        raise ValueError("uncertainties must lie in the closed interval [0, 1]")
    if np.any(errors < 0.0):
        raise ValueError("trajectory errors must be non-negative")
    if not isinstance(n_bins, (int, np.integer)) or isinstance(n_bins, bool) or n_bins < 1:
        raise ValueError("n_bins must be a positive integer")

    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    total = len(uncertainties)

    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (uncertainties >= bin_edges[i]) & (
                uncertainties <= bin_edges[i + 1]
            )
        else:
            mask = (uncertainties >= bin_edges[i]) & (
                uncertainties < bin_edges[i + 1]
            )
        if mask.sum() == 0:
            continue
        bin_size = mask.sum()
        mean_confidence = 1.0 - uncertainties[mask].mean()
        accuracy = np.clip(1.0 - errors[mask] / 5.0, 0, 1).mean()
        ece += (bin_size / total) * abs(accuracy - mean_confidence)

    return float(ece)
