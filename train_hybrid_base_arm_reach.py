#!/usr/bin/env python3

import os
import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from spot_mpc_controller import JointPDController


MODEL_PATH = "reach_scene.xml"

RUN_NAME = "rl_hybrid_base_arm_reach_hold"
SAVE_DIR = f"rl_runs/{RUN_NAME}"
CHECKPOINT_DIR = f"{SAVE_DIR}/checkpoints"
BEST_DIR = f"{SAVE_DIR}/best_model"
LOG_DIR = f"{SAVE_DIR}/logs"

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(BEST_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

CHECKPOINT_TO_LOAD = None

BASE_BODY_NAME = "body"
TARGET_BODY_NAME = "ball"
EE_BODY_NAME = "arm_link_fngr"

LEG_ACTUATOR_NAMES = [
    "fl_hx", "fl_hy", "fl_kn",
    "fr_hx", "fr_hy", "fr_kn",
    "hl_hx", "hl_hy", "hl_kn",
    "hr_hx", "hr_hy", "hr_kn",
]

ARM_ACTUATOR_NAMES = [
    "arm_sh0",
    "arm_sh1",
    "arm_el0",
    "arm_el1",
    "arm_wr0",
    "arm_wr1",
]

BASE_Z = 0.55
BASE_QUAT = np.array([1.0, 0.0, 0.0, 0.0])

MAX_EPISODE_STEPS = 500
CONTROL_STEPS = 5

MAX_BASE_VX = 0.16
ARM_DELTA_SCALE = 0.025

SUCCESS_DIST = 0.18
HOLD_STEPS_REQUIRED = 5

TABLE_X_MIN = 1.35 - 0.28
TABLE_X_MAX = 1.35 + 0.28
TABLE_Y_MIN = -0.18
TABLE_Y_MAX = 0.18
TABLE_TOP_Z = 0.32

TARGET_ALLOCATION_RATIO = 0.45
MIN_MOTION_FOR_RATIO_REWARD = 0.04


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def quat_to_euler(q):
    w, x, y, z = q
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


class HybridBaseArmReachHoldEnv(gym.Env):
    def __init__(self, render_mode=None):
        super().__init__()

        self.model = mujoco.MjModel.from_xml_path(MODEL_PATH)
        self.data = mujoco.MjData(self.model)

        self.render_mode = render_mode
        self.viewer = None

        self.leg_pd = JointPDController(self.model, LEG_ACTUATOR_NAMES, kp=20.0, kd=8.0)
        self.arm_pd = JointPDController(self.model, ARM_ACTUATOR_NAMES, kp=25.0, kd=4.0)

        self.base_qadr = self.find_base_freejoint_qpos_start()

        self.target_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, TARGET_BODY_NAME
        )
        self.ee_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, EE_BODY_NAME
        )

        if self.target_id < 0:
            raise RuntimeError(f"Could not find target body: {TARGET_BODY_NAME}")
        if self.ee_id < 0:
            raise RuntimeError(f"Could not find end-effector body: {EE_BODY_NAME}")

        # action = base_vx + 6 arm joint target deltas
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(7,),
            dtype=np.float32,
        )

        # obs = ee-target, base-target, arm q, base x, pitch, hold fraction,
        #       base motion, arm motion, allocation ratio
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(3 + 3 + 6 + 1 + 1 + 1 + 1 + 1 + 1,),
            dtype=np.float32,
        )

        self.q_leg_stand = np.array([
            0.0, 0.20, -0.40,
            0.0, 0.20, -0.40,
            0.0, 0.20, -0.40,
            0.0, 0.20, -0.40,
        ])

        # Slightly varied starts, but still easy.
        self.base_start_choices = [-0.25, -0.20, -0.15, -0.10]

        self.commanded_base_x = -0.20
        self.commanded_base_y = 0.0

        self.arm_cmd = None
        self.q_leg_start = None

        self.prev_error = None
        self.step_count = 0
        self.hold_steps = 0

        self.initial_base_x = None
        self.initial_arm_q = None
        self.base_motion = 0.0
        self.arm_motion = 0.0

        self.last_base_step_motion = 0.0
        self.last_arm_step_motion = 0.0

    def find_base_freejoint_qpos_start(self):
        for jid in range(self.model.njnt):
            if self.model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
                body_id = self.model.jnt_bodyid[jid]
                body_name = mujoco.mj_id2name(
                    self.model, mujoco.mjtObj.mjOBJ_BODY, body_id
                )
                if body_name == BASE_BODY_NAME:
                    return self.model.jnt_qposadr[jid]
        raise RuntimeError("Could not find base freejoint")

    def set_base_pose(self, x, y):
        self.data.qpos[self.base_qadr + 0] = x
        self.data.qpos[self.base_qadr + 1] = y
        self.data.qpos[self.base_qadr + 2] = BASE_Z
        self.data.qpos[self.base_qadr + 3:self.base_qadr + 7] = BASE_QUAT
        self.data.qvel[self.base_qadr:self.base_qadr + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def get_arm_q(self):
        return self.arm_pd.get_current_q(self.data)

    def get_allocation_ratio(self):
        return self.base_motion / (self.base_motion + self.arm_motion + 1e-8)

    def get_obs(self):
        mujoco.mj_forward(self.model, self.data)

        target_pos = self.data.xpos[self.target_id].copy()
        ee_pos = self.data.xpos[self.ee_id].copy()
        base_pos = self.data.qpos[0:3].copy()
        arm_q = self.get_arm_q()

        _, pitch, _ = quat_to_euler(self.data.qpos[3:7])

        hold_fraction = self.hold_steps / float(HOLD_STEPS_REQUIRED)
        allocation_ratio = self.get_allocation_ratio()

        obs = np.concatenate([
            ee_pos - target_pos,
            base_pos - target_pos,
            arm_q,
            np.array([base_pos[0]]),
            np.array([pitch]),
            np.array([hold_fraction]),
            np.array([self.base_motion]),
            np.array([self.arm_motion]),
            np.array([allocation_ratio]),
        ])

        obs = np.nan_to_num(obs, nan=0.0, posinf=10.0, neginf=-10.0)
        obs = np.clip(obs, -10.0, 10.0)

        return obs.astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        mujoco.mj_resetData(self.model, self.data)

        self.commanded_base_x = float(self.np_random.choice(self.base_start_choices))
        self.commanded_base_y = 0.0
        self.set_base_pose(self.commanded_base_x, self.commanded_base_y)

        self.q_leg_start = self.leg_pd.get_current_q(self.data)
        self.arm_cmd = self.arm_pd.get_current_q(self.data)

        self.step_count = 0
        self.hold_steps = 0

        self.base_motion = 0.0
        self.arm_motion = 0.0
        self.last_base_step_motion = 0.0
        self.last_arm_step_motion = 0.0

        self.initial_base_x = self.commanded_base_x
        self.initial_arm_q = self.arm_cmd.copy()

        mujoco.mj_forward(self.model, self.data)

        target_pos = self.data.xpos[self.target_id].copy()
        ee_pos = self.data.xpos[self.ee_id].copy()
        self.prev_error = np.linalg.norm(ee_pos - target_pos)

        return self.get_obs(), {}

    def bad_state(self):
        if not np.all(np.isfinite(self.data.qpos)):
            return True
        if not np.all(np.isfinite(self.data.qvel)):
            return True
        if not np.all(np.isfinite(self.data.ctrl)):
            return True
        return False

    def compute_reward(self, action):
        target_pos = self.data.xpos[self.target_id].copy()
        ee_pos = self.data.xpos[self.ee_id].copy()
        base_x = self.data.qpos[0]

        error = np.linalg.norm(ee_pos - target_pos)
        error = float(np.clip(error, 0.0, 5.0))

        improvement = float(np.clip(self.prev_error - error, -0.05, 0.05))
        self.prev_error = error

        reward = 0.0

        # Main reaching objective
        reward += 10.0 * improvement
        reward += -0.4 * error

        # Milestone rewards
        if error < 0.50:
            reward += 0.5
        if error < 0.35:
            reward += 1.0
        if error < 0.25:
            reward += 8.0
        if error < 0.20:
            reward += 12.0
        if error < SUCCESS_DIST:
            reward += 25.0
            reward += 3.0 * self.hold_steps

        if self.hold_steps >= HOLD_STEPS_REQUIRED:
            reward += 80.0

        # Hybrid movement shaping
        base_step = self.last_base_step_motion
        arm_step = self.last_arm_step_motion

        base_active = base_step > 1e-4
        arm_active = arm_step > 1e-4

        # Reward simultaneous movement.
        if base_active and arm_active:
            reward += 0.08

        # Penalize one-sided behavior.
        if base_active and not arm_active:
            reward -= 0.04

        if arm_active and not base_active:
            reward -= 0.02

        total_motion = self.base_motion + self.arm_motion

        # Episode-level allocation reward, only after enough motion occurred.
        if total_motion > MIN_MOTION_FOR_RATIO_REWARD:
            allocation_ratio = self.get_allocation_ratio()

            # Smooth reward centered around target allocation ratio.
            ratio_error = allocation_ratio - TARGET_ALLOCATION_RATIO
            reward += 2.0 * np.exp(-18.0 * ratio_error * ratio_error)

            # Explicitly punish extremes.
            if allocation_ratio > 0.80:
                reward -= 1.0

            if allocation_ratio < 0.15:
                reward -= 0.6

        # Avoid scraping table
        ee_inside_table_xy = (
            TABLE_X_MIN <= ee_pos[0] <= TABLE_X_MAX
            and TABLE_Y_MIN <= ee_pos[1] <= TABLE_Y_MAX
        )

        if ee_inside_table_xy and ee_pos[2] < TABLE_TOP_Z + 0.03:
            reward -= 5.0

        if ee_pos[2] < TABLE_TOP_Z:
            reward -= 2.0

        # Avoid driving too far into table
        if base_x > TABLE_X_MIN - 0.35:
            reward -= 2.0

        # Effort regularization
        reward -= 0.02 * abs(action[0])
        reward -= 0.008 * np.linalg.norm(action[1:])

        reward = float(np.nan_to_num(reward, nan=-50.0, posinf=50.0, neginf=-50.0))
        reward = float(np.clip(reward, -50.0, 50.0))

        return reward, error

    def step(self, action):
        action = np.nan_to_num(action, nan=0.0, posinf=1.0, neginf=-1.0)
        action = np.clip(action, -1.0, 1.0)

        dt = self.model.opt.timestep * CONTROL_STEPS

        old_base_x = self.commanded_base_x
        old_arm_cmd = self.arm_cmd.copy()

        # Fake base drive.
        # Still allow forward/backward, but less strongly base-first than before.
        base_vx = MAX_BASE_VX * action[0]
        base_vx = np.clip(base_vx, -0.08, MAX_BASE_VX)

        target_x = self.data.xpos[self.target_id][0]
        max_base_x = target_x - 0.55

        new_base_x = self.commanded_base_x + base_vx * dt
        new_base_x = min(new_base_x, max_base_x)
        new_base_x = float(np.clip(new_base_x, -1.0, 0.75))

        self.commanded_base_x = new_base_x
        self.set_base_pose(self.commanded_base_x, self.commanded_base_y)

        # Arm command update
        self.arm_cmd = self.arm_cmd + ARM_DELTA_SCALE * action[1:]

        arm_low = np.array([-1.5, -2.2, -2.2, -1.5, -1.5, -1.5])
        arm_high = np.array([1.5, 1.2, 2.4, 1.5, 1.8, 1.5])
        self.arm_cmd = np.clip(self.arm_cmd, arm_low, arm_high)

        self.last_base_step_motion = abs(self.commanded_base_x - old_base_x)
        self.last_arm_step_motion = np.linalg.norm(self.arm_cmd - old_arm_cmd)

        self.base_motion += self.last_base_step_motion
        self.arm_motion += self.last_arm_step_motion

        # Leg standing controller
        stand_alpha = smoothstep(min(1.0, self.step_count / 50.0))
        q_leg_cmd = (1.0 - stand_alpha) * self.q_leg_start + stand_alpha * self.q_leg_stand

        tau_leg = self.leg_pd.compute(self.data, q_leg_cmd)
        tau_arm = self.arm_pd.compute(self.data, self.arm_cmd)

        ctrl = tau_leg + tau_arm
        ctrl = np.nan_to_num(ctrl, nan=0.0, posinf=80.0, neginf=-80.0)
        ctrl = np.clip(ctrl, -80.0, 80.0)

        for _ in range(CONTROL_STEPS):
            self.set_base_pose(self.commanded_base_x, self.commanded_base_y)
            self.data.ctrl[:] = ctrl
            mujoco.mj_step(self.model, self.data)
            self.set_base_pose(self.commanded_base_x, self.commanded_base_y)

            if self.bad_state():
                obs = np.zeros(self.observation_space.shape, dtype=np.float32)
                info = {
                    "error": 999.0,
                    "base_x": self.commanded_base_x,
                    "hold_steps": self.hold_steps,
                    "success": 0,
                    "base_motion": self.base_motion,
                    "arm_motion": self.arm_motion,
                    "allocation_ratio": self.get_allocation_ratio(),
                    "bad_state": 1,
                }
                return obs, -50.0, True, False, info

        reward, error = self.compute_reward(action)

        if error < SUCCESS_DIST:
            self.hold_steps += 1
        else:
            self.hold_steps = 0

        self.step_count += 1

        terminated = self.hold_steps >= HOLD_STEPS_REQUIRED
        truncated = self.step_count >= MAX_EPISODE_STEPS

        allocation_ratio = self.get_allocation_ratio()

        obs = self.get_obs()

        info = {
            "error": error,
            "base_x": self.commanded_base_x,
            "hold_steps": self.hold_steps,
            "success": int(terminated),
            "base_motion": self.base_motion,
            "arm_motion": self.arm_motion,
            "allocation_ratio": allocation_ratio,
            "last_base_step_motion": self.last_base_step_motion,
            "last_arm_step_motion": self.last_arm_step_motion,
            "bad_state": 0,
        }

        return obs, reward, terminated, truncated, info

    def render(self):
        if self.viewer is None:
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
        self.viewer.sync()

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None


def make_env():
    return Monitor(HybridBaseArmReachHoldEnv(), LOG_DIR)


if __name__ == "__main__":
    train_env = DummyVecEnv([make_env])
    eval_env = DummyVecEnv([make_env])

    checkpoint_callback = CheckpointCallback(
        save_freq=25_000,
        save_path=CHECKPOINT_DIR,
        name_prefix="ppo_hybrid_base_arm_reach_hold",
        save_replay_buffer=False,
        save_vecnormalize=False,
    )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=BEST_DIR,
        log_path=LOG_DIR,
        eval_freq=50_000,
        deterministic=True,
        render=False,
    )

    if CHECKPOINT_TO_LOAD is not None and os.path.exists(CHECKPOINT_TO_LOAD):
        print(f"Loading checkpoint: {CHECKPOINT_TO_LOAD}")
        model = PPO.load(
            CHECKPOINT_TO_LOAD,
            env=train_env,
            tensorboard_log=LOG_DIR,
            device="auto",
        )
    else:
        print("Starting new hybrid base-arm model")
        model = PPO(
            "MlpPolicy",
            train_env,
            verbose=1,
            tensorboard_log=LOG_DIR,
            learning_rate=1e-4,
            n_steps=2048,
            batch_size=256,
            gamma=0.98,
            gae_lambda=0.95,
            ent_coef=0.01,
            clip_range=0.15,
            max_grad_norm=0.5,
            device="auto",
        )

    model.learn(
        total_timesteps=5_000_000,
        callback=[checkpoint_callback, eval_callback],
        progress_bar=True,
        reset_num_timesteps=True,
    )

    final_path = os.path.join(SAVE_DIR, "final_model")
    model.save(final_path)

    print(f"Saved final model to: {final_path}")
    print(f"Checkpoints saved in: {CHECKPOINT_DIR}")
    print(f"Best model saved in: {BEST_DIR}")
