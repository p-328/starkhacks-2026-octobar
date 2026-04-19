"""
Centralized configuration for the Cup-Pour VLA application.
All tunable parameters, policy hub IDs, and hardware settings.
"""

from dataclasses import dataclass, field


@dataclass
class CupPourConfig:
    """Top-level configuration for the cup-pour VLA pipeline."""

    # ─── Policy Hub IDs (placeholder — replace with your trained models) ────
    # These are HuggingFace Hub repo IDs or local paths to pretrained checkpoints.
    detection_policy_id: str = "your-hf-username/cup-detection-smolvla"
    pick_and_pour_policy_id: str = "your-hf-username/cup-pick-pour-smolvla"

    # ─── VLM Backbone ───────────────────────────────────────────────────────
    vlm_model_name: str = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"

    # ─── Task Prompts ───────────────────────────────────────────────────────
    detection_prompt: str = "Are there two cups visible in the scene? Answer yes or no."
    pick_pour_prompt: str = (
        "Pick up the cup on the left and pour its contents into the cup on the right."
    )

    # ─── Robot Hardware ─────────────────────────────────────────────────────
    robot_type: str = "so100_follower"
    robot_port: str = "COM3"  # Windows COM port; Linux might be /dev/ttyUSB0
    robot_id: str = "cup_pour_robot"

    # ─── Camera Settings ────────────────────────────────────────────────────
    camera_index: int = 0
    camera_width: int = 640
    camera_height: int = 480
    camera_fps: int = 30
    # This key must match what the pretrained model expects
    camera_key: str = "camera1"

    # ─── Inference Settings ─────────────────────────────────────────────────
    device: str = "cuda"  # "cuda" or "cpu"
    max_detection_steps: int = 50
    max_pour_steps: int = 300
    detection_check_interval: int = 10  # Re-check detection every N steps

    # ─── Action Chunking ────────────────────────────────────────────────────
    chunk_size: int = 50
    n_action_steps: int = 50

    # ─── Control Loop ───────────────────────────────────────────────────────
    control_frequency_hz: float = 30.0

    # ─── State Machine ──────────────────────────────────────────────────────
    class States:
        IDLE = "IDLE"
        DETECTING = "DETECTING"
        PICKING = "PICKING"
        POURING = "POURING"
        DONE = "DONE"
        ERROR = "ERROR"
