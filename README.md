# When should the base move during a reach?

River Adkins · MIT undergraduate thesis · Spring 2026

I studied how a mobile manipulator can divide a reach between driving and moving its arm. Space operations motivated the broader work on uneven terrain and stability. This release isolates a table-reaching experiment in MuJoCo. The base pose is commanded directly along x, so success here says little about traction or walking on lunar terrain.

## Experiment

I built standing and gait prototypes, integrated joint PD control with a Gymnasium environment and trained a Stable-Baselines3 PPO policy. The policy adjusts forward speed and six arm commands. The reward includes a preference for a base motion ratio of 0.45. Initial base x is drawn from four positions between −0.25 and −0.10 m.

```mermaid
flowchart LR
    A[Relative positions and robot state] --> B[PPO]
    B --> C[Base x command]
    B --> D[Arm increments]
    C --> E[MuJoCo Spot scene]
    D --> E
    E --> A
    E --> F[Distance, hold count and motion ratio]
```

## Archived evaluation

The policy met the criterion from all four starting positions, keeping the finger body within 0.18 m of the ball for five consecutive control steps. The evaluation ran 100 episodes, but the policy and simulation are deterministic and the start is drawn from four fixed positions, so the log repeats four distinct runs. The averages below are weighted by how often each start was drawn. Mean final distance was 0.1441 m, mean closest distance was 0.1225 m and episodes averaged 238.28 steps.

**The motion split missed its target.** The mean ratio was 0.0459 against a target of 0.45. Its numerator sums absolute commanded base travel. Its denominator adds the sum of arm command change norms. This mixes translation and joint angles, so the ratio depends on scaling and cannot measure energy or physical work. Reaching does not demonstrate grasping, disturbance recovery or hardware performance.

## Reproduce

Run `python3 summarize.py` from the repository root to recompute these metrics from evidence/episode_summary.csv using only the standard library.

For a new training run, use Python 3.11 and Git. Obtain the Spot description separately and review the [Menagerie model and license](https://github.com/google-deepmind/mujoco_menagerie/tree/affef0836947b64cc06c4ab1cbf0152835693374/boston_dynamics_spot).

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
git clone https://github.com/google-deepmind/mujoco_menagerie.git external/mujoco_menagerie
git -C external/mujoco_menagerie checkout affef0836947b64cc06c4ab1cbf0152835693374
python prepare_model.py
python train_hybrid_base_arm_reach.py
python evaluate_hybrid_policy.py
python summarize.py eval_results/hybrid_final_eval/episode_summary.csv
```

Training requests five million timesteps. The evaluator expects rl_runs/rl_hybrid_base_arm_reach_hold/final_model.zip. Back up earlier runs before reusing these paths. No weights or meshes are bundled. The summary and local mesh path conversion were checked. Fresh installation, training and policy evaluation remain unverified. Random initialization and unpinned dependencies can change results.
