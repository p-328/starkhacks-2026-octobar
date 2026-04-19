"""
Policy loading utilities for the Cup-Pour VLA application.

Loads SmolVLA models and their processor pipelines from
HuggingFace Hub repos or local checkpoint directories.
"""

import logging
from dataclasses import dataclass

import torch
from lerobot.policies.smolvla import SmolVLAPolicy
from lerobot.policies import make_pre_post_processors

from config import CupPourConfig

logger = logging.getLogger(__name__)


@dataclass
class LoadedPolicy:
    """Bundle a model with its pre/post-processors for easy passing around."""

    model: SmolVLAPolicy
    preprocessor: object  # PolicyProcessorPipeline
    postprocessor: object  # PolicyProcessorPipeline


def load_policy(hub_id: str, device: str) -> LoadedPolicy:
    """
    Load a SmolVLA policy checkpoint and its processor pipelines.

    Args:
        hub_id:  HuggingFace Hub repo ID (e.g. "your-hf-username/cup-detection-smolvla")
                 or a local directory path to a saved checkpoint.
        device:  Target device string ("cuda" or "cpu").

    Returns:
        A LoadedPolicy dataclass containing the model, preprocessor, and postprocessor.
    """
    logger.info("Loading SmolVLA policy from: %s", hub_id)

    model = SmolVLAPolicy.from_pretrained(hub_id)
    model.to(device)
    model.eval()

    preprocessor, postprocessor = make_pre_post_processors(
        model.config,
        hub_id,
        preprocessor_overrides={
            "device_processor": {"device": device},
        },
    )

    logger.info("Policy loaded successfully on %s.", device)
    return LoadedPolicy(model=model, preprocessor=preprocessor, postprocessor=postprocessor)


def load_all_policies(cfg: CupPourConfig) -> dict[str, LoadedPolicy]:
    """
    Load every policy needed for the cup-pour pipeline.

    Returns:
        A dict mapping logical names to LoadedPolicy instances:
          - "detection"   → the cup-detection VLA
          - "pick_pour"   → the pick-and-pour VLA
    """
    device = cfg.device

    policies = {
        "detection": load_policy(cfg.detection_policy_id, device),
        "pick_pour": load_policy(cfg.pick_and_pour_policy_id, device),
    }

    logger.info("All policies loaded.")
    return policies
