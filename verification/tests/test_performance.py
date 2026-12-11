import copy
import math
import unittest

from conformance.performance import LM_RELEASE_POLICY, _fingerprint, _t_critical, assess


def runs(prefix, log_ratios, direction="lower"):
    return [
        {
            "run_id": f"{prefix}-{index}",
            "baseline_session": f"session-{index // 10}",
            "candidate_session": f"session-{index // 10}",
            "baseline": 100.0,
            "candidate": 100.0 * math.exp(value if direction == "lower" else -value),
        }
        for index, value in enumerate(log_ratios)
    ]


def calibration(noise=0.001, metric_class="stable", direction="lower"):
    return {
        "schema_version": 1,
        "phase": "calibrate",
        "protocol": {
            "protocol_id": "benchmark-v1",
            "baseline_artifact": "baseline-sha256",
            "candidate_artifact": "candidate-sha256",
            "family_confidence": 0.95,
            "log_ratio_model": "independent_normal",
            "metrics": {"latency": {"direction": direction, "class": metric_class}},
        },
        "baseline_artifact": "baseline-sha256",
        "candidate_artifact": "baseline-sha256",
        "samples": {"latency": runs("aa", [-noise, noise] * 15, direction)},
    }


def evaluation(log_ratios, aa=None):
    frozen = assess(aa or calibration())
    if frozen["status"] != "PASS":
        raise AssertionError(frozen)
    direction = frozen["frozen_protocol"]["metrics"]["latency"]["direction"]
    return {
        "schema_version": 1,
        "phase": "evaluate",
        "frozen_protocol": frozen["frozen_protocol"],
        "protocol_fingerprint": frozen["protocol_fingerprint"],
        "baseline_artifact": "baseline-sha256",
        "candidate_artifact": "candidate-sha256",
        "samples": {"latency": runs("ab", log_ratios, direction)},
    }


class PerformanceTests(unittest.TestCase):
    def test_lm_release_target_and_ceiling_for_latency_and_throughput(self):
        for direction in ("lower", "higher"):
            aa = calibration(direction=direction)
            aa["protocol"]["regression_policy"] = LM_RELEASE_POLICY
            for regression, status, target in (
                (0.019, "PASS", True),
                (0.03, "PASS", False),
                (0.051, "FAIL", False),
            ):
                with self.subTest(direction=direction, regression=regression):
                    value = math.log1p(regression) if direction == "lower" else -math.log1p(-regression)
                    result = assess(evaluation([value] * 30, aa))
                    self.assertEqual(result["status"], status)
                    self.assertEqual(result["metrics"]["latency"]["target_met"], target)
            result = assess(evaluation([0.035, 0.065] * 15, aa))
            self.assertEqual(result["status"], "INCONCLUSIVE")

    def test_lm_release_policy_cannot_be_changed_after_calibration(self):
        aa = calibration()
        aa["protocol"]["regression_policy"] = LM_RELEASE_POLICY
        document = evaluation([math.log1p(0.03)] * 30, aa)
        del document["frozen_protocol"]["protocol"]["regression_policy"]
        self.assertEqual(assess(document)["status"], "INVALID")

    def test_student_t_quantiles_not_normal_shortcut(self):
        self.assertAlmostEqual(_t_critical(29, 0.025), 2.045229642132703, places=10)
        self.assertAlmostEqual(_t_critical(1, 0.025), 12.706204736432095, places=9)
        self.assertGreater(_t_critical(29, 0.0125), _t_critical(29, 0.025))

    def test_calibration_and_equal_or_improved_candidate_pass(self):
        self.assertEqual(assess(calibration())["status"], "PASS")
        for values in ([0.0] * 30, [-0.01] * 30, [-0.001, 0.001] * 15):
            with self.subTest(values=values[:2]):
                self.assertEqual(assess(evaluation(values))["status"], "PASS")

    def test_confirmed_large_and_tiny_regressions_fail(self):
        for regression in (0.02, 0.000001):
            with self.subTest(regression=regression):
                doc = evaluation([regression] * 30)
                result = assess(doc)
                self.assertEqual(result["status"], "FAIL")
                if regression < 0.001:
                    self.assertLess(regression, result["metrics"]["latency"]["epsilon"])

    def test_uncertain_result_is_not_a_pass(self):
        result = assess(evaluation([-0.01, 0.01] * 15))
        self.assertEqual(result["status"], "INCONCLUSIVE")
        self.assertLess(result["metrics"]["latency"]["ci_log_lower"], 0)

    def test_higher_is_better_uses_same_regression_sign(self):
        aa = calibration(direction="higher")
        self.assertEqual(assess(evaluation([-0.01] * 30, aa))["status"], "PASS")
        self.assertEqual(assess(evaluation([0.01] * 30, aa))["status"], "FAIL")

    def test_noise_caps_and_aa_drift_block_freezing(self):
        self.assertEqual(assess(calibration(0.04))["status"], "INCONCLUSIVE")
        self.assertEqual(
            assess(calibration(0.04, metric_class="tail"))["status"], "PASS"
        )
        self.assertEqual(
            assess(calibration(0.07, metric_class="cold"))["status"], "INCONCLUSIVE"
        )
        doc = calibration()
        doc["samples"]["latency"] = runs("aa", [0.000001] * 30)
        self.assertEqual(assess(doc)["status"], "INCONCLUSIVE")

    def test_nonfinite_zero_negative_and_boolean_measurements_rejected(self):
        for value in (math.nan, math.inf, -math.inf, 0, -1, True, "1", 10**1000):
            with self.subTest(value=str(value)[:20]):
                doc = evaluation([0.0] * 30)
                doc["samples"]["latency"][0]["candidate"] = value
                self.assertEqual(assess(doc)["status"], "INVALID")

    def test_missing_metric_duplicate_run_and_session_mismatch_rejected(self):
        for mutation in (
            lambda d: d["samples"].clear(),
            lambda d: d["samples"]["latency"].append(
                copy.deepcopy(d["samples"]["latency"][0])
            ),
            lambda d: d["samples"]["latency"][0].update(candidate_session="other"),
            lambda d: d["samples"]["latency"].pop(),
            lambda d: [
                r.update(baseline_session="one", candidate_session="one")
                for r in d["samples"]["latency"]
            ],
        ):
            doc = evaluation([0.0] * 30)
            mutation(doc)
            self.assertEqual(assess(doc)["status"], "INVALID")

    def test_artifacts_fingerprint_epsilon_and_reused_aa_rejected(self):
        for mutation in (
            lambda d: d.update(baseline_artifact="other"),
            lambda d: d.update(candidate_artifact="other"),
            lambda d: d.update(protocol_fingerprint="sha256:wrong"),
            lambda d: d["frozen_protocol"]["metrics"]["latency"].update(epsilon=0.01),
            lambda d: d.update(
                samples=copy.deepcopy(d["frozen_protocol"]["aa_samples"])
            ),
        ):
            doc = evaluation([0.0] * 30)
            mutation(doc)
            self.assertEqual(assess(doc)["status"], "INVALID")
        doc = evaluation([0.0] * 30)
        doc["frozen_protocol"]["metrics"]["latency"]["epsilon"] = 0.009
        doc["protocol_fingerprint"] = _fingerprint(doc["frozen_protocol"])
        self.assertEqual(assess(doc)["status"], "INVALID")

    def test_family_adjustment_and_complete_family_required(self):
        doc = calibration()
        single = assess(doc)["metrics"]["latency"]["critical_t"]
        doc["protocol"]["metrics"]["latency2"] = {
            "direction": "lower",
            "class": "stable",
        }
        doc["samples"]["latency2"] = copy.deepcopy(doc["samples"]["latency"])
        result = assess(doc)
        self.assertEqual(result["status"], "PASS")
        self.assertGreater(result["metrics"]["latency"]["critical_t"], single)
        doc["samples"]["latency2"][0]["run_id"] = "different"
        self.assertEqual(assess(doc)["status"], "INVALID")

    def test_one_regression_cannot_be_offset_by_other_metric(self):
        aa = calibration()
        aa["protocol"]["metrics"]["second"] = {"direction": "lower", "class": "stable"}
        aa["samples"]["second"] = copy.deepcopy(aa["samples"]["latency"])
        frozen = assess(aa)
        doc = evaluation([-0.1] * 30)
        doc["frozen_protocol"] = frozen["frozen_protocol"]
        doc["protocol_fingerprint"] = frozen["protocol_fingerprint"]
        doc["samples"]["second"] = runs("ab", [0.000001] * 30)
        self.assertEqual(assess(doc)["status"], "FAIL")
        doc["samples"]["second"] = runs("ab", [-0.1, 0.1] * 15)
        self.assertEqual(assess(doc)["status"], "INCONCLUSIVE")

    def test_sampling_plan_cannot_change_after_calibration(self):
        doc = evaluation([0.0] * 40)
        self.assertEqual(assess(doc)["status"], "INVALID")
        doc = evaluation([0.0] * 30)
        doc["samples"]["latency"][0].update(
            baseline_session="session-1", candidate_session="session-1"
        )
        self.assertEqual(assess(doc)["status"], "INVALID")

    def test_malformed_schema_and_unsupported_model_rejected(self):
        for mutation in (
            lambda d: d.update(schema_version=True),
            lambda d: d.update(unrecognized_field=1),
            lambda d: d["protocol"].update(log_ratio_model="normal-because-n-30"),
            lambda d: d["protocol"].update(family_confidence=0.90),
            lambda d: d["protocol"]["metrics"]["latency"].update(direction="fast"),
            lambda d: d["protocol"]["metrics"]["latency"].update(epsilon=0.1),
            lambda d: d.update(candidate_artifact="candidate-sha256"),
        ):
            doc = calibration()
            mutation(doc)
            self.assertEqual(assess(doc)["status"], "INVALID")
        self.assertEqual(assess([])["status"], "INVALID")


if __name__ == "__main__":
    unittest.main()
