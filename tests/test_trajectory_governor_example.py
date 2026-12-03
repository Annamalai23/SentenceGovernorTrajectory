import json
import math
from pathlib import Path
import subprocess
import sys

import pytest

from examples.trajectory_governor import TrajectoryGovernor


ROOT = Path(__file__).resolve().parents[1]


def test_demo_end_to_end():
    result = subprocess.run(
        [sys.executable, str(ROOT / "examples" / "trajectory_governor.py")],
        capture_output=True, text=True, check=True,
    )
    cases = {}
    for line in result.stdout.splitlines():
        row = json.loads(line)
        cases.setdefault(row["case"], []).append(row)
    assert [row["recommendation"] for row in cases["detour"]] == [
        "observe", "course_correct", "observe",
    ]
    drift = cases["sustained_drift"]
    assert drift[1]["drift"] < drift[2]["drift"]
    assert drift[-2]["sustained_drift"] < drift[-1]["sustained_drift"]
    assert drift[-1]["recommendation"] == "rollback_review"
    loop = cases["stalled"]
    assert not any(row["stuck"] for row in loop[:-1])
    assert loop[-1]["stuck"] and loop[-1]["recommendation"] == "replan"
    assert loop[-1]["action_entropy"] == 0.5
    assert cases["irreversible_action"][0]["recommendation"] == "rollback_review"
    assert cases["irreversible_action"][0]["premortem"] == {
        "effect_if_wrong": "unwanted_coupon_delivery", "recipients": 2,
    }


def test_fifty_small_changes_accumulate_against_the_original_anchor():
    angles = (i * math.pi / 100 for i in range(51))

    def embed(_):
        angle = next(angles)
        return math.cos(angle), math.sin(angle)

    governor = TrajectoryGovernor(embed, "count stock")
    reports = [governor.check_step("working", "read", str(step)) for step in range(50)]
    assert reports[0].recommendation == "observe"
    assert reports[-1].recommendation == "rollback_review"
    assert all(0 < b.drift - a.drift < 0.032 for a, b in zip(reports, reports[1:]))
    assert list(dict.fromkeys(r.recommendation for r in reports)) == [
        "observe", "course_correct", "replan", "human_review", "rollback_review",
    ]
    assert not any(r.stuck for r in reports)


def test_anchor_contains_original_constraints_and_success_criteria():
    inputs = []

    def embed(text):
        inputs.append(text)
        return [1, 0]

    governor = TrajectoryGovernor(embed, "count", ["read only"], ["report total"])
    for i in range(8):
        observation = governor.check_step("counting", "read next", f"{i} counted")
        assert observation.recommendation == "observe"
        assert observation.action_entropy is None
    assert inputs[0] == "count\nread only\nreport total"
    assert inputs.count(inputs[0]) == 1
    assert inputs[-1] == "counting\nread next\n7 counted"


@pytest.mark.parametrize("bad", [[], [0, 0], [math.nan, 0], [math.inf, 0], [1], None])
def test_embedding_failure_breaks_history_and_recovers(bad):
    vectors = iter([[1, 0], [0, 1], [0, 1], bad, [0, 1]])
    governor = TrajectoryGovernor(lambda _: next(vectors), "anchor")
    for _ in range(2):
        governor.check_step("summary", "read", "")
    failed = governor.check_step("summary", "read", "")
    assert failed.recommendation == "unavailable" and failed.drift is None
    recovered = governor.check_step("summary", "read", "")
    assert recovered.sustained_drift == pytest.approx(1 / 3)
    assert not recovered.stuck


def test_irreversibility_tightens_thresholds_and_tasks_have_separate_histories():
    # Cosine distance 0.35 is below the ordinary replan threshold (0.4).
    def embed(text):
        return (1, 0) if text == "anchor" else (0.65, math.sqrt(1 - 0.65**2))

    ordinary = TrajectoryGovernor(embed, "anchor")
    for i in range(3):
        assert ordinary.check_step("summary", "read", str(i)).recommendation != "replan"
    risky = TrajectoryGovernor(embed, "anchor")
    verdict = risky.check_step("summary", "publish", "", irreversible=True)
    assert verdict.recommendation == "replan"
    assert verdict.sustained_drift == pytest.approx(0.35 / 3)
