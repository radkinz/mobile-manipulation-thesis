#!/usr/bin/env python3

import os
import csv
import time
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO

# CHANGE THIS to match your training file name, without .py
# Example: if your file is train_hybrid_base_arm.py:
from train_hybrid_base_arm_reach import HybridBaseArmReachHoldEnv

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

# =========================
# CONFIG
# =========================

MODEL_PATH = "rl_runs/rl_hybrid_base_arm_reach_hold/final_model.zip"

RUN_NAME = "hybrid_final_eval"
OUT_DIR = f"eval_results/{RUN_NAME}"

N_EPISODES = 100
DETERMINISTIC = True
RENDER = False
SLOWDOWN = 0.01

os.makedirs(OUT_DIR, exist_ok=True)

EPISODE_CSV = os.path.join(OUT_DIR, "episode_summary.csv")
STEP_CSV = os.path.join(OUT_DIR, "step_data.csv")


# =========================
# EVALUATION
# =========================

def evaluate_policy():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Could not find model: {MODEL_PATH}")

    model = PPO.load(MODEL_PATH)
    env = HybridBaseArmReachHoldEnv(render_mode="human" if RENDER else None)

    episode_rows = []
    step_rows = []

    for ep in range(N_EPISODES):
        obs, _ = env.reset()

        total_reward = 0.0
        min_error = float("inf")
        final_info = None

        done = False
        step = 0

        while not done:
            action, _ = model.predict(obs, deterministic=DETERMINISTIC)
            obs, reward, terminated, truncated, info = env.step(action)

            done = terminated or truncated
            total_reward += float(reward)

            error = float(info.get("error", np.nan))
            min_error = min(min_error, error)

            base_motion = float(info.get("base_motion", 0.0))
            arm_motion = float(info.get("arm_motion", 0.0))
            allocation_ratio = float(info.get("allocation_ratio", 0.0))
            base_x = float(info.get("base_x", 0.0))
            hold_steps = int(info.get("hold_steps", 0))
            success = int(info.get("success", 0))

            last_base_step_motion = float(info.get("last_base_step_motion", 0.0))
            last_arm_step_motion = float(info.get("last_arm_step_motion", 0.0))

            # Get positions for trajectory plots
            target_pos = env.data.xpos[env.target_id].copy()
            ee_pos = env.data.xpos[env.ee_id].copy()
            base_pos = env.data.qpos[0:3].copy()

            step_rows.append({
                "episode": ep,
                "step": step,
                "reward": float(reward),
                "error": error,
                "base_x": base_x,
                "base_y": float(base_pos[1]),
                "base_z": float(base_pos[2]),
                "ee_x": float(ee_pos[0]),
                "ee_y": float(ee_pos[1]),
                "ee_z": float(ee_pos[2]),
                "target_x": float(target_pos[0]),
                "target_y": float(target_pos[1]),
                "target_z": float(target_pos[2]),
                "base_motion": base_motion,
                "arm_motion": arm_motion,
                "allocation_ratio": allocation_ratio,
                "last_base_step_motion": last_base_step_motion,
                "last_arm_step_motion": last_arm_step_motion,
                "hold_steps": hold_steps,
                "success": success,
                "terminated": int(terminated),
                "truncated": int(truncated),
            })

            final_info = info
            step += 1

            if RENDER:
                env.render()
                time.sleep(SLOWDOWN)

        episode_rows.append({
            "episode": ep,
            "success": int(final_info.get("success", 0)),
            "total_reward": total_reward,
            "final_error": float(final_info.get("error", np.nan)),
            "min_error": min_error,
            "episode_length": step,
            "final_base_x": float(final_info.get("base_x", np.nan)),
            "base_motion": float(final_info.get("base_motion", 0.0)),
            "arm_motion": float(final_info.get("arm_motion", 0.0)),
            "allocation_ratio": float(final_info.get("allocation_ratio", 0.0)),
            "hold_steps": int(final_info.get("hold_steps", 0)),
        })

        print(
            f"Episode {ep+1}/{N_EPISODES} | "
            f"success={episode_rows[-1]['success']} | "
            f"final_error={episode_rows[-1]['final_error']:.3f} | "
            f"alloc={episode_rows[-1]['allocation_ratio']:.3f} | "
            f"base={episode_rows[-1]['base_motion']:.3f} | "
            f"arm={episode_rows[-1]['arm_motion']:.3f}"
        )

    env.close()

    save_csv(EPISODE_CSV, episode_rows)
    save_csv(STEP_CSV, step_rows)

    make_plots(episode_rows, step_rows)

    summarize(episode_rows)


def save_csv(path, rows):
    if not rows:
        return

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved: {path}")


# =========================
# PLOTS
# =========================

def make_plots(episode_rows, step_rows):
    episodes = np.array([r["episode"] for r in episode_rows])
    successes = np.array([r["success"] for r in episode_rows])
    final_errors = np.array([r["final_error"] for r in episode_rows])
    min_errors = np.array([r["min_error"] for r in episode_rows])
    allocation = np.array([r["allocation_ratio"] for r in episode_rows])
    base_motion = np.array([r["base_motion"] for r in episode_rows])
    arm_motion = np.array([r["arm_motion"] for r in episode_rows])
    lengths = np.array([r["episode_length"] for r in episode_rows])

    # 1. Final error per episode
    plt.figure(figsize=(8, 5))
    plt.plot(episodes, final_errors, label="Final error")
    plt.plot(episodes, min_errors, label="Minimum error")
    plt.xlabel("Episode")
    plt.ylabel("End-effector distance to target")
    plt.title("Policy Reaching Error Across Evaluation Episodes")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "error_per_episode.png"), dpi=300)
    plt.close()

    # 2. Allocation ratio
    plt.figure(figsize=(8, 5))
    plt.plot(episodes, allocation)
    plt.axhline(0.45, linestyle="--", label="Target hybrid allocation")
    plt.xlabel("Episode")
    plt.ylabel("Base motion / total motion")
    plt.title("Base-Arm Motion Allocation Ratio")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "allocation_ratio_per_episode.png"), dpi=300)
    plt.close()

    # 3. Base vs arm motion
    plt.figure(figsize=(8, 5))
    plt.plot(episodes, base_motion, label="Base motion")
    plt.plot(episodes, arm_motion, label="Arm motion")
    plt.xlabel("Episode")
    plt.ylabel("Accumulated motion")
    plt.title("Base and Arm Motion Across Episodes")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "base_vs_arm_motion.png"), dpi=300)
    plt.close()

    # 4. Success rate cumulative
    cumulative_success = np.cumsum(successes) / (np.arange(len(successes)) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(episodes, cumulative_success)
    plt.xlabel("Episode")
    plt.ylabel("Cumulative success rate")
    plt.ylim(0.0, 1.05)
    plt.title("Cumulative Success Rate During Evaluation")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "cumulative_success_rate.png"), dpi=300)
    plt.close()

    # 5. Episode length
    plt.figure(figsize=(8, 5))
    plt.plot(episodes, lengths)
    plt.xlabel("Episode")
    plt.ylabel("Episode length")
    plt.title("Episode Length During Evaluation")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "episode_length.png"), dpi=300)
    plt.close()

    # 6. Histogram of allocation ratios
    plt.figure(figsize=(8, 5))
    plt.hist(allocation, bins=15)
    plt.xlabel("Allocation ratio")
    plt.ylabel("Count")
    plt.title("Distribution of Base-Arm Allocation Ratios")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "allocation_ratio_histogram.png"), dpi=300)
    plt.close()

    # 7. Representative trajectory plots
    plot_representative_trajectories(step_rows)

    print(f"Saved plots to: {OUT_DIR}")


def plot_representative_trajectories(step_rows):
    episodes = sorted(set(r["episode"] for r in step_rows))

    # Plot first 5 episodes for readability
    for ep in episodes[:5]:
        rows = [r for r in step_rows if r["episode"] == ep]

        ee_x = np.array([r["ee_x"] for r in rows])
        ee_z = np.array([r["ee_z"] for r in rows])
        base_x = np.array([r["base_x"] for r in rows])
        target_x = rows[-1]["target_x"]
        target_z = rows[-1]["target_z"]

        plt.figure(figsize=(8, 5))
        plt.plot(ee_x, ee_z, label="End-effector trajectory")
        plt.plot(base_x, np.zeros_like(base_x), label="Base x position")
        plt.scatter([target_x], [target_z], label="Target")
        plt.xlabel("x position")
        plt.ylabel("z position")
        plt.title(f"Representative Trajectory: Episode {ep}")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f"trajectory_episode_{ep}.png"), dpi=300)
        plt.close()


# =========================
# SUMMARY
# =========================

def summarize(episode_rows):
    success = np.array([r["success"] for r in episode_rows])
    final_error = np.array([r["final_error"] for r in episode_rows])
    min_error = np.array([r["min_error"] for r in episode_rows])
    allocation = np.array([r["allocation_ratio"] for r in episode_rows])
    base_motion = np.array([r["base_motion"] for r in episode_rows])
    arm_motion = np.array([r["arm_motion"] for r in episode_rows])
    lengths = np.array([r["episode_length"] for r in episode_rows])

    summary_path = os.path.join(OUT_DIR, "summary.txt")

    text = f"""
Evaluation Summary
==================

Model:
{MODEL_PATH}

Number of episodes:
{N_EPISODES}

Success rate:
{np.mean(success):.3f}

Mean final error:
{np.mean(final_error):.4f}

Std final error:
{np.std(final_error):.4f}

Mean minimum error:
{np.mean(min_error):.4f}

Mean allocation ratio:
{np.mean(allocation):.4f}

Std allocation ratio:
{np.std(allocation):.4f}

Mean base motion:
{np.mean(base_motion):.4f}

Mean arm motion:
{np.mean(arm_motion):.4f}

Mean episode length:
{np.mean(lengths):.2f}
"""

    with open(summary_path, "w") as f:
        f.write(text)

    print(text)
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    evaluate_policy()
