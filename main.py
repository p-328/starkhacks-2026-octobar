"""
Cup-Pour VLA Application — Entry Point
=======================================

A SmolVLA-powered pipeline that:
  1. Monitors a camera for two cups in the scene.
  2. When detected, picks up one cup and pours into the other.

Usage:
    python main.py                       # Run with defaults
    python main.py --device cpu          # Force CPU inference
    python main.py --robot-port COM5     # Override serial port
    python main.py --camera-index 1      # Use a different camera
    python main.py --dry-run             # Detection-only mode (no robot)
"""

import argparse
import logging
import signal
import sys
import time

from config import CupPourConfig

# ─── Logging Setup ──────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(name)-20s │ %(levelname)-7s │ %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("cup_pour")


# ─── Graceful Shutdown ──────────────────────────────────────────────────────
_shutdown_requested = False


def _signal_handler(sig, frame):
    global _shutdown_requested
    logger.info("Shutdown requested (signal %d).", sig)
    _shutdown_requested = True


signal.signal(signal.SIGINT, _signal_handler)


# ─── CLI Arguments ──────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cup-Pour VLA Application")
    parser.add_argument("--device", type=str, default=None, help="cuda or cpu")
    parser.add_argument("--robot-port", type=str, default=None, help="Serial port (e.g. COM3)")
    parser.add_argument("--camera-index", type=int, default=None, help="Camera device index")
    parser.add_argument("--dry-run", action="store_true", help="Detection-only, no robot actions")
    parser.add_argument(
        "--detection-policy",
        type=str,
        default=None,
        help="Override detection policy Hub ID or path",
    )
    parser.add_argument(
        "--pour-policy",
        type=str,
        default=None,
        help="Override pick-pour policy Hub ID or path",
    )
    return parser.parse_args()


def apply_overrides(cfg: CupPourConfig, args: argparse.Namespace) -> CupPourConfig:
    """Apply CLI overrides to the config."""
    if args.device:
        cfg.device = args.device
    if args.robot_port:
        cfg.robot_port = args.robot_port
    if args.camera_index is not None:
        cfg.camera_index = args.camera_index
    if args.detection_policy:
        cfg.detection_policy_id = args.detection_policy
    if args.pour_policy:
        cfg.pick_and_pour_policy_id = args.pour_policy
    return cfg


# ─── Main Loop ──────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    cfg = CupPourConfig()
    cfg = apply_overrides(cfg, args)

    logger.info("=" * 60)
    logger.info("  Cup-Pour VLA Application")
    logger.info("  Device:  %s", cfg.device)
    logger.info("  Robot:   %s @ %s", cfg.robot_type, cfg.robot_port)
    logger.info("  Camera:  index=%d  %dx%d@%dfps", cfg.camera_index, cfg.camera_width, cfg.camera_height, cfg.camera_fps)
    logger.info("=" * 60)

    # ── 1. Load policies ────────────────────────────────────────────────
    logger.info("Loading policies...")
    from policy_loader import load_all_policies

    policies = load_all_policies(cfg)

    # ── 2. Connect robot ────────────────────────────────────────────────
    robot = None
    if not args.dry_run:
        from robot_setup import build_robot

        robot = build_robot(cfg)
    else:
        logger.info("DRY-RUN mode — skipping robot connection.")
        # In dry-run, we still need a camera for detection
        from robot_setup import build_standalone_camera

        camera = build_standalone_camera(cfg)
        logger.info("Using standalone camera for detection-only mode.")

    # ── 3. State machine ────────────────────────────────────────────────
    if not args.dry_run:
        from state_machine import CupPourStateMachine

        sm = CupPourStateMachine(robot=robot, policies=policies, cfg=cfg)
    else:
        sm = None

    # ── 4. Control loop ─────────────────────────────────────────────────
    period = 1.0 / cfg.control_frequency_hz
    States = CupPourConfig.States

    logger.info("Entering control loop at %.1f Hz...", cfg.control_frequency_hz)

    try:
        while not _shutdown_requested:
            t_start = time.perf_counter()

            if args.dry_run:
                # Detection-only loop
                import cv2
                import numpy as np

                frame = camera.read()
                cv2.imshow("Cup Detection (Dry Run)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            else:
                state = sm.tick()

                if state == States.DONE:
                    logger.info("Task completed. Resetting for next episode...")
                    time.sleep(2.0)
                    sm.reset()

                if state == States.ERROR:
                    logger.error("Error state reached. Attempting reset...")
                    time.sleep(3.0)
                    sm.reset()

            # Busy-wait to maintain precise control frequency
            elapsed = time.perf_counter() - t_start
            sleep_time = period - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    except KeyboardInterrupt:
        logger.info("Keyboard interrupt.")
    finally:
        logger.info("Shutting down...")
        if robot is not None:
            robot.disconnect()
        if args.dry_run:
            camera.disconnect()
            try:
                import cv2
                cv2.destroyAllWindows()
            except Exception:
                pass
        logger.info("Goodbye.")


if __name__ == "__main__":
    main()
