"""tests/test_project3.py — Bayesian A/B Test Predictor"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
from bayesian_ab import BayesianABPredictor, ExperimentArm, SequentialBayesianTest


@pytest.fixture
def predictor():
    return BayesianABPredictor(seed=42)


def test_arm_conversion_rate():
    arm = ExperimentArm("A", impressions=1000, conversions=100)
    assert arm.conversion_rate == pytest.approx(0.1)


def test_arm_beta_params():
    arm = ExperimentArm("A", impressions=1000, conversions=200)
    assert arm.alpha == 201   # 1 + conversions
    assert arm.beta  == 801   # 1 + (impressions - conversions)


def test_prob_b_beats_a_high_when_b_better(predictor):
    control   = ExperimentArm("A", 10000, 300)
    treatment = ExperimentArm("B", 10000, 450)   # clearly better
    result = predictor.analyse(control, treatment)
    assert result.prob_b_beats_a > 0.95


def test_prob_b_beats_a_low_when_b_worse(predictor):
    control   = ExperimentArm("A", 10000, 450)
    treatment = ExperimentArm("B", 10000, 300)   # clearly worse
    result = predictor.analyse(control, treatment)
    assert result.prob_b_beats_a < 0.05


def test_expected_lift_sign(predictor):
    control   = ExperimentArm("A", 5000, 200)
    treatment = ExperimentArm("B", 5000, 250)
    result = predictor.analyse(control, treatment)
    assert result.expected_lift > 0   # B is better, lift should be positive


def test_result_fields(predictor):
    control   = ExperimentArm("A", 5000, 200)
    treatment = ExperimentArm("B", 5000, 200)
    result = predictor.analyse(control, treatment)
    assert result.winner in ("control", "treatment", "undecided")
    assert 0 <= result.prob_b_beats_a <= 1
    assert result.risk_of_wrong_decision >= 0
    assert result.confidence in ("low", "medium", "high")


def test_sequential_test_history():
    import numpy as np
    test = SequentialBayesianTest()
    rng = np.random.default_rng(7)

    for day in range(1, 8):
        n = day * 500
        c = ExperimentArm("A", n, int(n * 0.05))
        t = ExperimentArm("B", n, int(n * 0.07))
        test.update(day, c, t)

    assert len(test.history) == 7
    assert test.history[-1]["day"] == 7


def test_sequential_summary_keys():
    import numpy as np
    test = SequentialBayesianTest()
    rng = np.random.default_rng(42)
    for day in range(1, 5):
        n = day * 1000
        c = ExperimentArm("A", n, int(n * 0.05))
        t = ExperimentArm("B", n, int(n * 0.08))
        test.update(day, c, t)
    summary = test.summary()
    for key in ["decided_on_day", "total_days", "final_winner", "final_prob"]:
        assert key in summary


def test_winner_label(predictor):
    control   = ExperimentArm("control", 20000, 600)
    treatment = ExperimentArm("treatment", 20000, 900)
    result = predictor.analyse(control, treatment, business_threshold=0.95)
    assert result.winner == "treatment"
