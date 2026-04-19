"""
Robot & camera initialization for the Cup-Pour VLA application.
Encapsulates hardware setup so the main loop stays clean.
"""

import logging

from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig
from lerobot.robots.so_follower import SO100Follower, SO100FollowerConfig

from config import CupPourConfig

logger = logging.getLogger(__name__)


def build_robot(cfg: CupPourConfig) -> SO100Follower:
    """
    Construct and connect the robot with attached cameras.

    Returns:
        A connected SO100Follower instance ready for observations and actions.
    """
    camera_configs = {
        cfg.camera_key: OpenCVCameraConfig(
            index_or_path=cfg.camera_index,
            width=cfg.camera_width,
            height=cfg.camera_height,
            fps=cfg.camera_fps,
        ),
    }

    robot_cfg = SO100FollowerConfig(
        port=cfg.robot_port,
        id=cfg.robot_id,
        cameras=camera_configs,
    )

    robot = SO100Follower(robot_cfg)
    logger.info("Connecting to robot on port %s ...", cfg.robot_port)
    robot.connect(calibrate=True)
    logger.info("Robot connected and calibrated.")
    return robot


def build_standalone_camera(cfg: CupPourConfig) -> OpenCVCamera:
    """
    Build a standalone camera (no robot) for detection-only mode or testing.

    Returns:
        A connected OpenCVCamera instance.
    """
    cam_cfg = OpenCVCameraConfig(
        index_or_path=cfg.camera_index,
        width=cfg.camera_width,
        height=cfg.camera_height,
        fps=cfg.camera_fps,
    )
    camera = OpenCVCamera(cam_cfg)
    camera.connect()
    logger.info("Standalone camera connected (index=%d).", cfg.camera_index)
    return camera
