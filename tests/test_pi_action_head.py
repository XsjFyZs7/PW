import io
import math
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

from dataset_components.decoders import decode_data
from dataset_components.transforms import add_goal_from_terminal_pose, center_shift
from dataset_components.robot import inject_episode_terminal_goal_pose
from pointworld.base import BaseModel
from pointworld.losses import _compute_goal_progress_losses, internal_loss_fn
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


def test_decode_data_converts_droid_terminal_goal_pose_to_tcp_frame():
    pose = np.array([0.1, -0.2, 0.3, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    raw_sample = {
        '__key__': 'ep_00003_flows-0:11',
        'camera_back_ext_initial_rgb.jpg': b'not-used-in-this-test',
        'camera_back_ext_initial_depth.npy': io.BytesIO(),
    }
    depth_buf = io.BytesIO()
    np.save(depth_buf, np.zeros((180, 320), dtype=np.float32))
    raw_sample['camera_back_ext_initial_depth.npy'] = depth_buf.getvalue()
    for key, value in {
        'camera_back_ext_intrinsic.npy': np.eye(3, dtype=np.float32),
        'camera_back_ext_extrinsic.npy': np.eye(4, dtype=np.float32),
        'gripper_pose.npy': pose[None, :],
        'episode_terminal_right_gripper_pose.npy': pose,
    }.items():
        buf = io.BytesIO()
        np.save(buf, value)
        raw_sample[key] = buf.getvalue()
    import cv2
    ok, jpg = cv2.imencode('.jpg', np.zeros((180, 320, 3), dtype=np.uint8))
    assert ok
    raw_sample['camera_back_ext_initial_rgb.jpg'] = jpg.tobytes()

    decoded = decode_data(raw_sample, domain='droid')

    assert decoded['gripper_pose'].shape == (1, 7)
    assert decoded['episode_terminal_right_gripper_pose'].shape == (7,)
    assert not np.allclose(decoded['gripper_pose'][0], pose)
    np.testing.assert_allclose(decoded['gripper_pose'][0], decoded['episode_terminal_right_gripper_pose'], atol=1e-6)


def test_center_shift_handles_episode_terminal_pose_vector():
    sample = {
        "scene_flows": np.zeros((11, 2, 3), dtype=np.float32),
        "robot_flows": np.zeros((11, 2, 3), dtype=np.float32),
        "right_gripper_pose": np.zeros((11, 7), dtype=np.float32),
        "episode_terminal_right_gripper_pose": np.zeros((7,), dtype=np.float32),
    }
    sample["scene_flows"][0] = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
    sample["robot_flows"][0] = np.array([[3.0, 0.0, 0.0], [3.0, 0.0, 0.0]], dtype=np.float32)
    sample["right_gripper_pose"][0, :3] = np.array([5.0, 0.0, 0.0], dtype=np.float32)
    sample["episode_terminal_right_gripper_pose"][:3] = np.array([7.0, 0.0, 0.0], dtype=np.float32)

    shifted = center_shift(sample)

    assert shifted["episode_terminal_right_gripper_pose"].shape == (7,)
    assert shifted["right_gripper_pose"].shape == (11, 7)


def test_inject_episode_terminal_goal_pose_requires_explicit_goal():
    sample = {
        "right_gripper_pose": torch.tensor(
            [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], [0.6, 0.5, 0.4, 0.0, 0.0, 0.0, 1.0]],
            dtype=torch.float32,
        ).numpy(),
        "episode_terminal_right_gripper_pose": torch.tensor([1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0], dtype=torch.float32).numpy(),
    }
    sample = inject_episode_terminal_goal_pose(sample)
    assert sample["episode_terminal_right_gripper_pose"].shape == (7,)
    torch.testing.assert_close(
        torch.from_numpy(sample["episode_terminal_right_gripper_pose"]),
        torch.tensor([1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0]),
    )


def test_add_goal_from_terminal_pose_prefers_explicit_trajectory_goal():
    sample = {
        "right_gripper_pose": torch.tensor(
            [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], [0.3, 0.2, 0.1, 0.0, 0.0, 0.0, 1.0]],
            dtype=torch.float32,
        ).numpy(),
        "episode_terminal_right_gripper_pose": torch.tensor([1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0], dtype=torch.float32).numpy(),
    }
    sample = add_goal_from_terminal_pose(sample)
    assert sample["goal_gripper_pose"].shape == (7,)
    torch.testing.assert_close(torch.from_numpy(sample["goal_gripper_pose"]), torch.tensor([1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0]))


def test_freeze_pointworld_backbone_keeps_action_modules_trainable():
    model = BaseModel.__new__(BaseModel)
    nn.Module.__init__(model)
    model.scene_feature_encoder = nn.Linear(3, 4)
    model.robot_proj = nn.Linear(3, 4)
    model.time_embed = nn.Linear(1, 4)
    model.robot_type_emb = nn.Parameter(torch.randn(4))
    model.dynamics_predictor = nn.Linear(4, 4)
    model.action_head = nn.Linear(4, 4)
    model.goal_encoder = nn.Linear(21, 4)
    model.freeze_pointworld_backbone = True
    BaseModel._freeze_pointworld_backbone(model)
    BaseModel.train(model, True)
    assert not any(p.requires_grad for p in model.scene_feature_encoder.parameters())
    assert not model.robot_type_emb.requires_grad
    assert all(p.requires_grad for p in model.action_head.parameters())
    assert all(p.requires_grad for p in model.goal_encoder.parameters())
    assert not model.scene_feature_encoder.training
    assert model.action_head.training


def test_internal_loss_fn_action_only_branch_uses_goal_and_progress_losses():
    angle = math.pi / 2.0
    goal_quat = torch.tensor([0.0, 0.0, math.sin(angle / 2.0), math.cos(angle / 2.0)], dtype=torch.float32)
    model = SimpleNamespace(
        args=SimpleNamespace(
            train_scene_loss=False,
            enable_action_head=True,
            action_loss_weight=2.0,
            goal_conditioned_action=True,
            goal_loss_weight=3.0,
            progress_loss_weight=4.0,
        ),
        device=torch.device("cpu"),
    )
    outputs = {
        "scene_flows": torch.zeros(1, 2, 1, 3),
        "action_loss": torch.tensor(1.25),
        "delta_ee_actions_for_loss": torch.tensor([[[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]]),
    }
    data_dict = {
        "gt_scene_flows": torch.zeros(1, 2, 1, 3),
        "right_gripper_pose": torch.tensor([[[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]]),
        "goal_gripper_pose": torch.cat([torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32), goal_quat.view(1, 4)], dim=-1),
        "__domain__": ["real"],
    }
    goal_loss, progress_loss = _compute_goal_progress_losses(outputs, data_dict)
    assert goal_loss.item() > 0.0
    total_loss, log_dict = internal_loss_fn(model, outputs, data_dict, True, 1e-6, 1e2, ["behavior"], 1e-3, 1.0)
    expected = 2.0 * outputs["action_loss"] + 3.0 * goal_loss + 4.0 * progress_loss
    torch.testing.assert_close(total_loss, expected)
    assert "action_loss" in log_dict and "goal_loss" in log_dict and "progress_loss" in log_dict
    assert "total_loss" in log_dict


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
