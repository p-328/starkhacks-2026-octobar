"""
Finite State Machine for the Cup-Pour VLA pipeline.

States:
  IDLE       →  Robot is waiting, camera is scanning.
  DETECTING  →  Actively checking for two cups in the scene.
  PICKING    →  Executing the pick portion of the pour policy.
  POURING    →  Executing the pour motion.
  DONE       →  Task completed successfully.
  ERROR      →  An unrecoverable error occurred.

Transitions are driven by the tick() method, which is called once
per control loop iteration in main.py.
"""

import logging
import time

from config import CupPourConfig
from inference import detect_two_cups, get_dataset_features, run_inference_step
from policy_loader import LoadedPolicy

logger = logging.getLogger(__name__)

States = CupPourConfig.States


class CupPourStateMachine:
    """Orchestrates the detection → pick → pour lifecycle."""

    def __init__(
        self,
        robot,
        policies: dict[str, LoadedPolicy],
        cfg: CupPourConfig,
    ):
        self.robot = robot
        self.detection_policy = policies["detection"]
        self.pick_pour_policy = policies["pick_pour"]
        self.cfg = cfg

        self.state = States.IDLE
        self.step_counter = 0
        self.ds_features = get_dataset_features(robot)

        logger.info("State machine initialized → %s", self.state)

    # ─── Public API ──────────────────────────────────────────────────

    def tick(self) -> str:
        """
        Execute one iteration of the state machine.

        Returns:
            The current state string after this tick.
        """
        handler = {
            States.IDLE: self._handle_idle,
            States.DETECTING: self._handle_detecting,
            States.PICKING: self._handle_picking,
            States.POURING: self._handle_pouring,
            States.DONE: self._handle_done,
            States.ERROR: self._handle_error,
        }.get(self.state)

        if handler is None:
            logger.error("Unknown state: %s", self.state)
            self.state = States.ERROR
            return self.state

        try:
            handler()
        except Exception:
            logger.exception("Exception in state %s", self.state)
            self.state = States.ERROR

        return self.state

    def reset(self):
        """Reset the state machine to IDLE for a new episode."""
        self.state = States.IDLE
        self.step_counter = 0
        self.detection_policy.model.reset()
        self.pick_pour_policy.model.reset()
        logger.info("State machine reset → IDLE")

    # ─── State Handlers ─────────────────────────────────────────────

    def _handle_idle(self):
        """Transition from IDLE → DETECTING."""
        logger.info("IDLE → DETECTING")
        self.detection_policy.model.reset()
        self.state = States.DETECTING
        self.step_counter = 0

    def _handle_detecting(self):
        """Scan for two cups. Transition to PICKING when found."""
        raw_obs = self.robot.get_observation()

        if detect_two_cups(raw_obs, self.detection_policy, self.ds_features, self.cfg):
            logger.info("Two cups detected! → PICKING")
            self.pick_pour_policy.model.reset()
            self.state = States.PICKING
            self.step_counter = 0
            return

        self.step_counter += 1
        if self.step_counter >= self.cfg.max_detection_steps:
            logger.warning(
                "Detection timed out after %d steps. Restarting scan.", self.step_counter
            )
            self.step_counter = 0

    def _handle_picking(self):
        """Execute the pick-and-pour policy (pick phase)."""
        raw_obs = self.robot.get_observation()

        action = run_inference_step(
            raw_obs=raw_obs,
            policy=self.pick_pour_policy,
            ds_features=self.ds_features,
            task=self.cfg.pick_pour_prompt,
            cfg=self.cfg,
        )
        self.robot.send_action(action)
        self.step_counter += 1

        # After half the budget, transition to the POURING phase label.
        # In practice the policy handles the full pick-pour motion;
        # the state split is for logging and potential intervention.
        if self.step_counter >= self.cfg.max_pour_steps // 2:
            logger.info("Pick phase complete → POURING")
            self.state = States.POURING
            self.step_counter = 0

    def _handle_pouring(self):
        """Continue executing the pick-and-pour policy (pour phase)."""
        raw_obs = self.robot.get_observation()

        action = run_inference_step(
            raw_obs=raw_obs,
            policy=self.pick_pour_policy,
            ds_features=self.ds_features,
            task=self.cfg.pick_pour_prompt,
            cfg=self.cfg,
        )
        self.robot.send_action(action)
        self.step_counter += 1

        if self.step_counter >= self.cfg.max_pour_steps // 2:
            logger.info("Pour phase complete → DONE")
            self.state = States.DONE

    def _handle_done(self):
        """Terminal state — task succeeded."""
        logger.info("Task DONE. Call reset() to run again.")

    def _handle_error(self):
        """Terminal state — something went wrong."""
        logger.error("In ERROR state. Call reset() to retry.")
