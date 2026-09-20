import math

import pytest
from types import SimpleNamespace

from core.ensemble_runtime import (
    apply_rmi_advantage_bonus,
    compose_exploration_reward,
    rollout_member_assignments,
    select_trainable_member_logprobs,
    apply_generated_token_rmi_bonus,
)


def test_rollout_member_assignment_matches_historical_ug_ttt_formula():
    assert rollout_member_assignments(epoch=0, group_size=8, member_count=5) == [0, 1, 2, 3, 4, 0, 1, 2]
    assert rollout_member_assignments(epoch=1, group_size=8, member_count=5) == [3, 4, 0, 1, 2, 3, 4, 0]


def test_rollout_member_assignment_rotates_uneven_remainder():
    assignments = [
        rollout_member_assignments(epoch=epoch, group_size=8, member_count=5)
        for epoch in range(5)
    ]
    extra_members = []
    for epoch_assignments in assignments:
        counts = [epoch_assignments.count(member) for member in range(5)]
        extra_members.append(tuple(index for index, count in enumerate(counts) if count == 2))
        assert sorted(counts) == [1, 1, 2, 2, 2]
    assert len(set(extra_members)) == 5


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"epoch": -1, "group_size": 8, "member_count": 5}, "epoch"),
        ({"epoch": 0, "group_size": 0, "member_count": 5}, "group_size"),
        ({"epoch": 0, "group_size": 8, "member_count": 1}, "at least two"),
    ],
)
def test_rollout_member_assignment_fails_closed(kwargs, message):
    with pytest.raises(ValueError, match=message):
        rollout_member_assignments(**kwargs)


def test_reporting_reward_does_not_define_optimizer_order():
    assert compose_exploration_reward(task_reward=0.25, uncertainty=0.8, rmi_coef=0.1) == pytest.approx(0.33)
    assert compose_exploration_reward(task_reward=0.25, uncertainty=100.0, rmi_coef=0.0) == pytest.approx(0.25)
    with pytest.raises(ValueError, match="non-negative"):
        compose_exploration_reward(task_reward=0.0, uncertainty=1.0, rmi_coef=-0.1)


def test_rmi_bonus_matches_historical_advantage_space_order():
    augmented, metrics = apply_rmi_advantage_bonus(
        [-1.0, 0.5, 1.5],
        [1.0, 2.0, 3.0],
        rmi_coef=0.1,
        beta=2.0,
    )
    # centered RMI is [-1, 0, 1], sample std is 1, and mean |adv| is 1.
    assert augmented == pytest.approx([-1.1, 0.5, 1.6])
    assert metrics["ug_ttt/gamma_eff"] == pytest.approx(0.1)
    assert metrics["ug_ttt/advantage_scale"] == pytest.approx(1.0)


def test_rmi_bonus_neutralizes_nonfinite_values_and_clips_gamma_ratio():
    augmented, metrics = apply_rmi_advantage_bonus(
        [1.0, -1.0],
        [float("nan"), 2.0],
        rmi_coef=0.2,
        beta=1_000.0,
        beta_ref=2.0,
        gamma_max_ratio=10.0,
    )
    assert all(math.isfinite(value) for value in augmented)
    assert metrics["ug_ttt/gamma_eff"] == pytest.approx(2.0)


def test_rmi_advantage_bonus_fails_closed_on_invalid_contract():
    with pytest.raises(ValueError, match="equal length"):
        apply_rmi_advantage_bonus([1.0], [1.0, 2.0], rmi_coef=0.1, beta=2.0)
    with pytest.raises(ValueError, match="beta_ref"):
        apply_rmi_advantage_bonus([1.0], [1.0], rmi_coef=0.1, beta=2.0, beta_ref=0.0)


def test_select_trainable_member_logprobs_removes_prompt_and_forced_tokens():
    assert select_trainable_member_logprobs(
        [[-9.0, -1.0, -2.0, -8.0], [-9.0, -1.5, -2.5, -8.0]],
        mask=[0.0, 1.0, 1.0, 0.0],
    ) == [[-1.0, -2.0], [-1.5, -2.5]]


def test_select_trainable_member_logprobs_fails_closed_on_partial_cohort():
    with pytest.raises(ValueError, match="at least two"):
        select_trainable_member_logprobs([[-1.0]], mask=[1.0])
    with pytest.raises(ValueError, match="align"):
        select_trainable_member_logprobs([[-1.0], [-1.0, -2.0]], mask=[1.0])
    with pytest.raises(ValueError, match="no trainable"):
        select_trainable_member_logprobs([[-1.0], [-1.0]], mask=[0.0])


@pytest.mark.runtime
def test_generated_token_rmi_annotation_preserves_execution_reward():
    rollout = SimpleNamespace(
        prompt_token_ids=[10, 11],
        completion_token_ids=[12, 13, 14],
        completion_mask=[1.0, 1.0, 0.0],
        reward=0.25,
        result_payload={},
    )
    metrics = apply_generated_token_rmi_bonus(
        rollout,
        member_logprobs=[
            [-9.0, -1.0, -2.0, -8.0],
            [-9.0, -2.0, -1.0, -8.0],
        ],
        rmi_coef=0.1,
        top_fraction=None,
    )
    assert metrics["ug_ttt/base_task_reward"] == pytest.approx(0.25)
    assert metrics["ug_ttt/generated_token_rmi"] > 0.0
    assert rollout.reward == pytest.approx(0.25)
    assert metrics["ug_ttt/augmented_reward"] == pytest.approx(
        0.25 + 0.1 * metrics["ug_ttt/generated_token_rmi"]
    )
    assert rollout.result_payload["ug_ttt/scored_members"] == 2.0
    assert rollout.result_payload["ug_ttt/scored_completion_tokens"] == 2.0
    with pytest.raises(RuntimeError, match="already applied"):
        apply_generated_token_rmi_bonus(
            rollout,
            member_logprobs=[[-9.0, -1.0, -2.0, -8.0], [-9.0, -2.0, -1.0, -8.0]],
            rmi_coef=0.1,
        )
