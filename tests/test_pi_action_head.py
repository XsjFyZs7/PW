import math

import torch

from pointworld.pi_action_head import (
    DeltaEEActionScales,
    DeltaQActionScales,
    FlowMatchingActionHead,
    build_delta_ee_action_targets,
    build_delta_q_action_targets,
    denormalize_delta_ee_actions,
    denormalize_delta_q_actions,
    normalize_delta_ee_actions,
    normalize_delta_q_actions,
)


def test_build_delta_ee_action_targets_from_gripper_pose():
    angle = 0.1
    quat0 = torch.tensor([0.0, 0.0, 0.0, 1.0])
    quat1 = torch.tensor([0.0, 0.0, math.sin(angle / 2.0), math.cos(angle / 2.0)])
    poses = torch.tensor(
        [
            [
                [0.0, 0.0, 0.0, *quat0.tolist()],
                [0.1, 0.0, 0.0, *quat1.tolist()],
                [0.1, 0.2, 0.0, *quat1.tolist()],
            ]
        ],
        dtype=torch.float32,
    )
    batch = {
        "right_gripper_pose": poses,
        "right_gripper_open": torch.tensor([[[0.0], [1.0], [0.0]]], dtype=torch.float32),
    }

    actions = build_delta_ee_action_targets(batch, horizon=2)

    assert actions.shape == (1, 2, 7)
    torch.testing.assert_close(actions[0, 0, :3], torch.tensor([0.1, 0.0, 0.0]))
    torch.testing.assert_close(actions[0, 0, 3:6], torch.tensor([0.0, 0.0, angle]), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(actions[0, :, 6], torch.tensor([1.0, -1.0]))


def test_delta_ee_normalization_round_trip():
    scales = DeltaEEActionScales(xyz=0.05, rot=0.25)
    actions = torch.tensor([[[0.05, -0.05, 0.0, 0.25, -0.25, 0.0, 1.0]]])

    normalized = normalize_delta_ee_actions(actions, scales, clip=0)
    restored = denormalize_delta_ee_actions(normalized, scales)

    torch.testing.assert_close(restored, actions)


def test_build_delta_q_action_targets_from_joint_positions():
    joints = torch.tensor(
        [[[0.0] * 7, [0.1] * 7, [0.3] * 7]],
        dtype=torch.float32,
    )
    actions = build_delta_q_action_targets({"joint_positions": joints}, horizon=2)
    assert actions.shape == (1, 2, 7)
    torch.testing.assert_close(actions[0, 0], torch.full((7,), 0.1))
    torch.testing.assert_close(actions[0, 1], torch.full((7,), 0.2))


def test_delta_q_normalization_round_trip():
    scales = DeltaQActionScales(q=0.25)
    actions = torch.tensor([[[0.25, -0.25, 0.0, 0.125, -0.125, 0.05, -0.05]]])
    normalized = normalize_delta_q_actions(actions, scales, clip=0)
    restored = denormalize_delta_q_actions(normalized, scales)
    torch.testing.assert_close(restored, actions)


def test_flow_matching_action_head_loss_and_sampling_shapes():
    torch.manual_seed(0)
    head = FlowMatchingActionHead(
        condition_dim=16,
        action_dim=7,
        action_horizon=4,
        hidden_dim=32,
        num_layers=2,
        num_heads=4,
        dropout=0.0,
        num_inference_steps=2,
    )
    condition_tokens = torch.randn(2, 6, 16)
    condition_mask = torch.tensor(
        [
            [True, True, True, False, False, False],
            [True, True, True, True, True, True],
        ]
    )
    actions = torch.randn(2, 4, 7)

    loss = head(condition_tokens, condition_mask, actions)
    sampled = head.sample(condition_tokens, condition_mask)

    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert sampled.shape == (2, 4, 7)
    assert torch.isfinite(sampled).all()
