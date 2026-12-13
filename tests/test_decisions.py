import pytest
from src.bayesian_ab import BayesianABPredictor, ExperimentArm, SequentialBayesianTest


def test_arm_integrity():
    with pytest.raises(ValueError):
        ExperimentArm("A", 3, 4)
    with pytest.raises(ValueError):
        BayesianABPredictor().analyse(ExperimentArm("A", 0, 0), ExperimentArm("B", 1, 0))


def test_confidence_is_symmetric():
    level = BayesianABPredictor._confidence_level
    assert level(.01, 10000) == level(.99, 10000) == "high"


def test_confidence_alone_is_not_a_decision():
    tracker = SequentialBayesianTest()
    tracker.history.append(dict(day=1, confidence="medium", winner="undecided", prob_b_beats_a=.91))
    assert tracker.summary()["decided_on_day"] is None
    tracker.history.append(dict(day=2, confidence="high", winner="A", prob_b_beats_a=.01))
    assert tracker.summary()["decided_on_day"] == 2
