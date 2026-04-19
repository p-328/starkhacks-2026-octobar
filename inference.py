"""
Core inference routines for the Cup-Pour VLA application.

Provides:
  - build_obs_frame():  convert raw robot observation to model-ready format
  - run_inference_step(): single-step action selection
  - detect_two_cups():   use the detection VLA to decide if two cups are present
"""

import logging

import torch
from lerobot.policies.utils import build_inference_frame, make_robot_action
from lerobot.utils.feature_utils import hw_to_dataset_features

from config import CupPourConfig
from policy_loader import LoadedPolicy

logger = logging.getLogger(__name__)


def get_dataset_features(robot) -> dict:
    """
    Derive the unified dataset feature map from the robot's hardware spec.

    This maps hardware motor positions and camera feeds into the naming
    convention the pretrained SmolVLA model expects.
    """
    action_feats = hw_to_dataset_features(robot.action_features, "action")
    obs_feats = hw_to_dataset_features(robot.observation_features, "observation")
    return {**action_feats, **obs_feats}


def build_obs_frame(
    raw_obs: dict,
    ds_features: dict,
    task: str,
    device: str = "cuda",
    robot_type: str | None = None,
) -> dict:
    """
    Convert a raw robot observation dict into a model-ready inference frame.

    This handles:
      - uint8 images → float32 [0, 1]
      - (H, W, C) → (C, H, W)
      - adding batch dimension
      - attaching the language task prompt
    """
    return build_inference_frame(
        observation=raw_obs,
        ds_features=ds_features,
        device=torch.device(device),
        task=task,
        robot_type=robot_type,
    )


def run_inference_step(
    raw_obs: dict,
    policy: LoadedPolicy,
    ds_features: dict,
    task: str,
    cfg: CupPourConfig,
) -> dict:
    """
    Run a single inference step: observation → preprocessor → model → postprocessor → action dict.

    Args:
        raw_obs:      Raw observation dict from robot.get_observation()
        policy:       LoadedPolicy (model + pre/post processors)
        ds_features:  Dataset feature map from get_dataset_features()
        task:         Natural language task prompt
        cfg:          Application config

    Returns:
        action_dict:  Named dict of action values ready for robot.send_action()
    """
    obs_frame = build_obs_frame(
        raw_obs=raw_obs,
        ds_features=ds_features,
        task=task,
        device=cfg.device,
        robot_type=cfg.robot_type,
    )

    obs = policy.preprocessor(obs_frame)

    with torch.no_grad():
        action_tensor = policy.model.select_action(obs)

    action_tensor = policy.postprocessor(action_tensor)
    action_dict = make_robot_action(action_tensor, ds_features)
    return action_dict


def detect_two_cups(
    raw_obs: dict,
    detection_policy: LoadedPolicy,
    ds_features: dict,
    cfg: CupPourConfig,
) -> bool:
    """
    Use the detection VLA to evaluate whether two cups are visible.

    Strategy:
      The detection model is a SmolVLA fine-tuned to respond to a
      yes/no visual question. We run inference and inspect the
      action output to determine the answer.

      NOTE: In practice, you might instead:
        (a) Use the VLM backbone directly for VQA (text generation), or
        (b) Use a separate object-detection model (YOLO, OWL-ViT, etc.)
      This scaffold uses the policy's action output as a binary signal
      — you will need to adapt this to your actual detection approach.

    Args:
        raw_obs:            Raw observation from the robot
        detection_policy:   The loaded detection VLA
        ds_features:        Dataset feature map
        cfg:                App config

    Returns:
        True if two cups are detected, False otherwise.
    """
    obs_frame = build_obs_frame(
        raw_obs=raw_obs,
        ds_features=ds_features,
        task=cfg.detection_prompt,
        device=cfg.device,
        robot_type=cfg.robot_type,
    )

    obs = detection_policy.preprocessor(obs_frame)

    with torch.no_grad():
        action_tensor = detection_policy.model.select_action(obs)

    action_tensor = detection_policy.postprocessor(action_tensor)

    # ──────────────────────────────────────────────────────────────────
    # PLACEHOLDER LOGIC: Interpret the action output as a detection signal.
    #
    # Replace this with your actual detection logic. Options:
    #   1. Threshold on a specific action dimension
    #   2. Use the VLM backbone .generate() for VQA text output
    #   3. Use a separate vision model (e.g., OWL-ViT, YOLO)
    #
    # For now, we treat the first element of the action tensor as a
    # confidence score: > 0.5 means "yes, two cups detected".
    # ──────────────────────────────────────────────────────────────────
    confidence = action_tensor["action"][0].item() if "action" in action_tensor else 0.0
    detected = confidence > 0.5

    logger.info("Cup detection confidence: %.3f → %s", confidence, "YES" if detected else "NO")
    return detected
