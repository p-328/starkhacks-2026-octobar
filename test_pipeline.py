"""
Smoke test for the Cup-Pour VLA pipeline.

Validates:
  - All imports resolve
  - Config instantiates correctly
  - Mock inference flow runs without errors (no real hardware needed)

Usage:
    python test_pipeline.py
"""

import sys


def test_config():
    """Verify config instantiation and defaults."""
    from config import CupPourConfig

    cfg = CupPourConfig()
    assert cfg.robot_type == "so100_follower"
    assert cfg.camera_key == "camera1"
    assert cfg.device in ("cuda", "cpu")
    assert cfg.max_pour_steps > 0
    print("  ✓ Config instantiation OK")


def test_imports():
    """Verify all critical imports resolve."""
    try:
        import torch
        print(f"  ✓ PyTorch {torch.__version__}")
        print(f"  ✓ CUDA available: {torch.cuda.is_available()}")
    except ImportError:
        print("  ✗ PyTorch not installed")
        return False

    try:
        import lerobot
        print(f"  ✓ LeRobot imported")
    except ImportError:
        print("  ✗ LeRobot not installed — run: pip install 'lerobot[smolvla]'")
        return False

    try:
        from lerobot.policies.smolvla import SmolVLAPolicy
        print("  ✓ SmolVLAPolicy importable")
    except ImportError:
        print("  ✗ SmolVLA not available — install with: pip install 'lerobot[smolvla]'")
        return False

    try:
        from lerobot.policies.utils import build_inference_frame, make_robot_action
        from lerobot.utils.feature_utils import hw_to_dataset_features
        from lerobot.policies import make_pre_post_processors
        print("  ✓ Inference utilities importable")
    except ImportError as e:
        print(f"  ✗ Missing utility: {e}")
        return False

    return True


def test_mock_inference():
    """
    Simulate a mock inference step using random tensors.
    This does NOT load a real model — it just validates the data flow.
    """
    import torch
    import numpy as np

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Simulate a raw observation dict (what robot.get_observation() returns)
    mock_obs = {
        "observation.state": np.random.randn(6).astype(np.float32),
        "observation.images.camera1": np.random.randint(
            0, 255, (480, 640, 3), dtype=np.uint8
        ),
    }

    # Simulate building an inference frame manually
    state_tensor = torch.from_numpy(mock_obs["observation.state"]).unsqueeze(0).to(device)
    image = mock_obs["observation.images.camera1"]
    image_tensor = (
        torch.from_numpy(image).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(device)
    )

    print(f"  ✓ State tensor:  {state_tensor.shape} on {state_tensor.device}")
    print(f"  ✓ Image tensor:  {image_tensor.shape} on {image_tensor.device}")
    print("  ✓ Mock inference data flow OK")


def main():
    print("=" * 50)
    print("  Cup-Pour VLA Pipeline — Smoke Test")
    print("=" * 50)

    print("\n[1/3] Config test:")
    test_config()

    print("\n[2/3] Import test:")
    imports_ok = test_imports()

    if imports_ok:
        print("\n[3/3] Mock inference test:")
        test_mock_inference()
    else:
        print("\n[3/3] Skipping mock inference (imports failed)")

    print("\n" + "=" * 50)
    print("  Smoke test complete.")
    print("=" * 50)


if __name__ == "__main__":
    main()
