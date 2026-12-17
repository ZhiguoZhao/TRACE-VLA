"""Unit tests for the validation-selected hyperparameter artifact.

Adapted from the Apache-2.0 OpenDriveVLA research implementation.
"""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from tracevla.validation_selection import load_validation_selection


class ValidationSelectionArtifactTest(unittest.TestCase):
    @staticmethod
    def _payload() -> dict:
        return {
            "schema_version": 1,
            "selection_complete": True,
            "selection_scope": "validation_only",
            "validation_split": {
                "dataset": "nuScenes-v1.0-trainval",
                "name": "official_val",
                "role": "validation",
                "sample_count": 6019,
                "sample_ids_sha256": "a" * 64,
            },
            "objective": "tracevla_planning_validation_v1",
            "epsilon_plan": 2.0,
            "theta_g": 0.50,
            "theta_a": 0.50,
            "gamma": 1.0,
            "candidate_config": {
                "num_candidates_nominal": 1,
                "num_candidates_expanded": 6,
                "support_cap_nominal": 4,
                "support_cap_expanded": 8,
                "corridor_radius_nominal": 2.0,
                "corridor_radius_expanded": 4.0,
            },
            "selection_provenance": {
                "calibration_labels_used": False,
                "test_labels_used": False,
                "future_inference_inputs_used": False,
            },
        }

    @staticmethod
    def _write(directory: str, payload, *, raw: str = None) -> Path:
        path = Path(directory) / "validation_selection.json"
        path.write_text(
            json.dumps(payload) if raw is None else raw,
            encoding="utf-8",
        )
        return path

    def test_valid_artifact_binds_split_config_and_raw_sha256(self):
        payload = self._payload()
        with tempfile.TemporaryDirectory() as directory:
            path = self._write(directory, payload)
            expected_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
            artifact = load_validation_selection(str(path))

        self.assertEqual(artifact.sha256, expected_sha256)
        self.assertEqual(artifact.validation_split.sample_count, 6019)
        self.assertEqual(artifact.candidate_config.num_candidates_expanded, 6)
        contract = artifact.contract()
        self.assertEqual(contract["artifact_sha256"], expected_sha256)
        self.assertEqual(contract["selection_scope"], "validation_only")
        artifact.require_config_match(artifact.selection_config())

    def test_runtime_config_mismatch_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            artifact = load_validation_selection(
                str(self._write(directory, self._payload()))
            )
        actual = artifact.selection_config()
        actual["theta_a"] = 0.46
        with self.assertRaisesRegex(ValueError, "config mismatch"):
            artifact.require_config_match(actual)

        incomplete = artifact.selection_config()
        incomplete.pop("gamma")
        with self.assertRaisesRegex(ValueError, "fields do not match"):
            artifact.require_config_match(incomplete)

    def test_incomplete_unknown_or_duplicate_fields_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            payload = self._payload()
            payload["selection_complete"] = False
            with self.assertRaisesRegex(ValueError, "selection_complete=true"):
                load_validation_selection(str(self._write(directory, payload)))

            payload = self._payload()
            payload["unexpected"] = 1
            with self.assertRaisesRegex(ValueError, r"extra=\['unexpected'\]"):
                load_validation_selection(str(self._write(directory, payload)))

            raw = json.dumps(self._payload())[:-1] + ',"gamma":2.0}'
            with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
                load_validation_selection(
                    str(self._write(directory, None, raw=raw))
                )

    def test_nonfinite_and_out_of_range_numbers_are_rejected(self):
        invalid_cases = (
            ("theta_g", float("nan"), "non-finite"),
            ("theta_a", 1.01, r"lie in \[0, 1\]"),
            ("epsilon_plan", 0.0, "must be positive"),
            ("gamma", -0.1, "must be non-negative"),
        )
        with tempfile.TemporaryDirectory() as directory:
            for field, value, message in invalid_cases:
                with self.subTest(field=field, value=value):
                    payload = self._payload()
                    payload[field] = value
                    with self.assertRaisesRegex(ValueError, message):
                        load_validation_selection(
                            str(self._write(directory, payload))
                        )

            payload = self._payload()
            payload["candidate_config"]["corridor_radius_expanded"] = float("inf")
            with self.assertRaisesRegex(ValueError, "non-finite"):
                load_validation_selection(str(self._write(directory, payload)))

    def test_calibration_test_or_future_informed_selection_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            for field in (
                "calibration_labels_used",
                "test_labels_used",
                "future_inference_inputs_used",
            ):
                with self.subTest(field=field):
                    payload = self._payload()
                    payload["selection_provenance"][field] = True
                    with self.assertRaisesRegex(ValueError, f"{field} must be false"):
                        load_validation_selection(
                            str(self._write(directory, payload))
                        )

            payload = self._payload()
            payload["validation_split"]["role"] = "calibration"
            with self.assertRaisesRegex(ValueError, "role must be 'validation'"):
                load_validation_selection(str(self._write(directory, payload)))

            payload = self._payload()
            payload["validation_split"]["name"] = "test"
            with self.assertRaisesRegex(ValueError, "calibration or test"):
                load_validation_selection(str(self._write(directory, payload)))

    def test_candidate_expansion_must_not_shrink_search(self):
        fields = (
            ("num_candidates_expanded", 0, "positive integer"),
            ("num_candidates_expanded", 1, None),
            ("support_cap_expanded", 2, "support cap"),
            ("corridor_radius_expanded", 1.0, "corridor radius"),
        )
        with tempfile.TemporaryDirectory() as directory:
            for field, value, message in fields:
                with self.subTest(field=field, value=value):
                    payload = self._payload()
                    if field == "num_candidates_expanded" and value == 1:
                        payload["candidate_config"]["num_candidates_nominal"] = 2
                        message = "candidate count"
                    payload["candidate_config"][field] = value
                    with self.assertRaisesRegex(ValueError, message):
                        load_validation_selection(
                            str(self._write(directory, payload))
                        )


if __name__ == "__main__":
    unittest.main()
