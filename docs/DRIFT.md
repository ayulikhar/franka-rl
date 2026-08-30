# RL.md — Franka Panda Cube-Pushing RL Project

This document describes the full reinforcement-learning pipeline in this
workspace so it can be regenerated in an identical folder. Follow it when
recreating the same set of files elsewhere. The two scripts `train_ppo.py`
and `simulate_ppo.py` are considered authoritative and must not be
modified — regenerate them byte-for-byte from their current contents.

## Project goal

Train a Stable-Baselines3 PPO policy that drives a Franka Panda arm with a
**closed** parallel-jaw gripper to push a red cube onto a green target zone
on a tabletop. Extra scene cubes exist in the MJCF but are parked off the
table at reset so they cannot interfere. Cube and target positions are
randomized every episode.

The simulator is MuJoCo (Python bindings, version ≥ 3.10). ROS is not used.

## Virtual environment — mandatory

**Do these steps before anything else — no exceptions.**

1. **Create the virtual environment first.** Before copying files, before
   installing packages, before running any script, create a dedicated venv:
   bash
   python3 -m venv ~/sb3_venv
   +2. **Never install packages into the system Python.** All `pip install`
   commands must be run with the venv active. Installing into the system
   Python will cause version conflicts and is not supported.
3. **Activate the venv before running any project script.** Every invocation
   of `train_ppo.py`, `simulate_ppo.py`, `evaluate_ppo.py`,
   `panda_push_env.py`, or any other file in this project must be executed
   with the venv active:
   bash
   source ~/sb3_venv/bin/activate
   +4. **The venv is the very first step when setting up in a new folder.** Create
   it before copying any project files or installing any dependencies.

## Scene reuse — do not recreate from scratch

When asked to create the RL environment, if the existing scene file
(`panda_pick_place_scene.xml`) is already present in the target folder, do
**NOT** recreate or overwrite it. Instead, reuse the existing scene and
generate only the RL-specific files that are missing:

- `panda_push_env.py`
- `train_ppo.py`
- `simulate_ppo.py`
- `evaluate_ppo.py`

Only create or replace the scene XML if it is explicitly absent or the user
explicitly requests a fresh scene.

## Required files

The target folder must end up with these files at its top level:

```
panda_pick_place_scene.xml   # MuJoCo scene: arm + table + red cube + target + extra cubes
panda_push_env.py            # Gymnasium env: registers PandaPush-v0
train_ppo.py                 # PPO training entry point (do not modify)
simulate_ppo.py              # MuJoCo viewer rollout of the trained policy (do not modify)
evaluate_ppo.py              # Headless / optional-viewer evaluation with success stats
```

Supporting MJCF assets referenced by `panda_pick_place_scene.xml`
(`panda.xml`, `hand.xml`, mesh files under `assets/`, textures, etc.) must
be copied alongside so the scene loads without missing-mesh errors.

Runtime output directories (created automatically by the scripts):

```
models/                      # ppo_panda_push.zip + ppo_panda_push_vecnorm.pkl
runs/ppo_panda_push/         # TensorBoard logs, checkpoints, best_model/, eval/
```

## Python environment

A single virtualenv must contain all three of:

- `mujoco` (≥ 3.10)
- `gymnasium` (≥ 1.0)
- `stable-baselines3` (≥ 2.9)

Also useful: `tensorboard`, `tqdm`, `rich` (progress bar during training).

Install example:

```bash
python3 -m venv ~/sb3_venv
source ~/sb3_venv/bin/activate
pip install mujoco gymnasium stable-baselines3 tensorboard tqdm rich
```

All subsequent commands assume this venv is active.

## Environment contract (`panda_push_env.py`)

`panda_push_env.py` registers the Gymnasium id `PandaPush-v0`. Its contract
is what `train_ppo.py`, `simulate_ppo.py`, and `evaluate_ppo.py` depend on,
so when regenerating it, preserve these exact specifications:

**Scene file loaded:** `panda_pick_place_scene.xml` (resolved relative to
the env module’s directory).

**Body / joint / actuator names expected in the MJCF:**

- Arm joints: `joint1` … `joint7`
- Arm actuators: `actuator1` … `actuator7`
- Gripper actuator: `actuator8` (held at 0 = closed throughout)
- Finger joints: `finger_joint1`, `finger_joint2`
- Bodies: `hand`, `left_finger` (used as the push contact point),
  `cube` (red, the one being pushed), `cube2` and `cube3` (extra,
  parked off-table each reset), `target_zone` (green pad; its
  `body_pos` is written directly to randomize the target).

**Observation (float32, 19 dims):**

```
[ ee_xyz(3), cube_xyz(3), target_xy(2),
  (cube - target)_xy(2), (ee - cube)_xy(2), arm_qpos(7) ]
```

where `ee` is the world position of the `left_finger` body (the closed
push point), not the hand center.

**Action (float32, shape=(2,), range [-1, 1]):** planar Cartesian delta
`(dx, dy)` for the push point, scaled by `action_scale` (default 0.01 m).
Z is servoed to a fixed `push_height` (0.025 m above the table) by damped
least-squares IK on the arm joints; the gripper actuator is re-asserted to
0 every physics substep so the fingers stay closed.

**Reset behavior:**

- `mj_resetData`, then park `cube2` / `cube3` at `(0, 0, -1)` with zero
  velocity.
- Sample red-cube xy in `x ∈ [0.40, 0.60]`, `y ∈ [-0.15, 0.15]`, place it
  just above the table.
- Sample target xy in the same box, rejecting samples closer than 0.10 m
  to the cube (max 30 attempts).
- Compute an approach point `APPROACH_OFFSET = 0.07 m` behind the cube
  along the cube→target line, clipped into the workspace box
  `x ∈ [0.30, 0.70]`, `y ∈ [-0.25, 0.25]`. Solve IK from a fixed
  `PUSH_HOME_Q` seed to place the closed fingers there at `push_height`.

**Reward (per step):**

```
r = 8.0 * (prev_cube_target_dist - cube_target_dist)         # progress
  - 1.0 * ||ee_xy - approach_xy||                            # stay behind cube
  - 40.0 * max(0, cube_z - rest_z)^2                         # penalize lift
  - 8.0 * (ee_z - push_height)^2                             # hold push height
  - 0.08 * ||action||^2                                      # control cost
  + 12.0  on success   /   - 8.0  on failure
```

where `approach_xy = cube_xy - 0.04 * (target - cube) / ||target - cube||`.

**Termination:**

- Success: cube-to-target xy distance `< success_radius` (default 0.03 m)
  AND cube lift `< 0.02 m`.
- Failure: cube falls off table (`z < TABLE_Z - 0.05`) OR is lifted more
  than `MAX_CUBE_LIFT = 0.04 m` above its rest height.
- Truncation: `step_count >= max_episode_steps` (default 200 during
  training, 500 in `simulate_ppo.py`).

**Info dict keys** (relied on by the training callbacks and evaluators):
`cube_target_dist`, `ee_cube_dist`, `cube_lift`, `is_success`,
`cube_fell`, `cube_lifted`.

**Registration:** the module pops any existing `PandaPush-v0` from
`gym.envs.registry` before re-registering so reloads pick up spec changes.

## Scene contract (`panda_pick_place_scene.xml`)

The MJCF must contain, at minimum, the names listed above (`joint1..7`,
`actuator1..8`, `finger_joint1/2`, `hand`, `left_finger`, `cube`, `cube2`,
`cube3`, `target_zone`). The red cube is a free-joint body with half-size
0.02 m sitting on a table at `z ≈ 0`. The target zone is a thin green pad
whose position is set by writing to `model.body_pos[target_zone]` at reset
time, so it must be a body whose pose the env can rewrite directly (not
baked into a joint). `cube2` and `cube3` must also be free-joint bodies so
they can be teleported off-table via qpos.

Actuators 1–7 are position actuators on the arm joints; actuator 8 drives
the closed-gripper tendon (kept at ctrl=0 for the push task).

## Training (`train_ppo.py`) — do not modify

Default command:

```bash
python train_ppo.py --total-timesteps 500000
```

Key defaults baked into the script:

- `--env-id PandaPush-v0`, `--n-envs 4`, `--seed 0`
- `--log-dir ./runs/ppo_panda_push`
- `--save-path ./models/ppo_panda_push.zip`
- `--vecnorm-path ./models/ppo_panda_push_vecnorm.pkl`
- Checkpoint every 50 000 env steps, evaluation every 25 000, 10 eval
  episodes.
- `VecNormalize(norm_obs=True, norm_reward=True, clip_obs=10.0)` on
  training; eval env has `norm_reward=False, training=False`.
- PPO hyperparameters: `lr=3e-4`, `n_steps=2048`, `batch_size=64`,
  `n_epochs=10`, `gamma=0.99`, `gae_lambda=0.95`, `clip_range=0.2`,
  `ent_coef=0.01`, `vf_coef=0.5`, `max_grad_norm=0.5`, `MlpPolicy`.

After training the script writes both the model zip and the VecNormalize
pickle to `./models/` and TensorBoard logs to `./runs/ppo_panda_push/tb/`.

## Watching the policy (`simulate_ppo.py`) — do not modify

```bash
python simulate_ppo.py                       # default 10 episodes, 500 steps each
python simulate_ppo.py --episodes 0          # loop forever until the window is closed
python simulate_ppo.py --stochastic          # sample instead of deterministic mean
python simulate_ppo.py --no-realtime         # run as fast as possible
```

The script:

1. Loads `./models/ppo_panda_push.zip` (falls back to
   `./runs/ppo_panda_push/best_model/best_model.zip` if the primary path
   is missing).
2. Loads `./models/ppo_panda_push_vecnorm.pkl` into a `DummyVecEnv`
   wrapper (with `training=False`, `norm_reward=False`); warns and runs
   without normalization if the pickle is missing.
3. Opens `mujoco.viewer.launch_passive` on the same `MjModel` / `MjData`
   the policy is stepping, so the viewer reflects the live rollout.
4. Prints per-episode reward, length, and success flag; on success it
   pauses ~2 s so the goal state is visible.
5. Reports overall success rate at the end.

## Evaluation (`evaluate_ppo.py`)

Headless-friendly evaluation with optional viewer:

```bash
python evaluate_ppo.py --episodes 20
python evaluate_ppo.py --render                # open the viewer during eval
python evaluate_ppo.py --stochastic --seed 42
```

Defaults point at `runs/ppo_panda_push/best_model/best_model.zip` and
`runs/ppo_panda_push/vecnormalize.pkl`; override with `--model` /
`--vecnorm` to evaluate the top-level `./models/` checkpoint instead.
Reports success rate, mean ± std reward, and mean episode length.

## End-to-end recipe in a fresh folder

1. Copy `panda.xml`, `hand.xml`, `panda_pick_place_scene.xml`, and the
   `assets/` mesh directory into the new folder.
2. Regenerate `panda_push_env.py` matching the contract in
   *Environment contract* above.
3. Regenerate `train_ppo.py`, `simulate_ppo.py`, and `evaluate_ppo.py`
   verbatim from this workspace (`train_ppo.py` and `simulate_ppo.py`
   must not be altered).
4. Activate the venv with `mujoco`, `gymnasium`, and `stable-baselines3`.
5. `python train_ppo.py --total-timesteps 500000` — produces
   `models/ppo_panda_push.zip` and `models/ppo_panda_push_vecnorm.pkl`.
6. `python simulate_ppo.py` to watch the trained policy push the cube.
7. `python evaluate_ppo.py --episodes 20` for quantitative success stats.

## Known behavior notes

- The gripper is deliberately never opened. Any code path that lets
  `actuator8` drift from 0 will let the fingers relax and the task
  changes character.
- The extra cubes (`cube2`, `cube3`) exist only because the source scene
  had them; they are teleported to `(0, 0, -1)` at every reset. If the
  regenerated MJCF omits them, `panda_push_env.py` tolerates missing
  bodies (it only parks the ones it finds), but keeping the same body
  set makes the two workspaces truly identical.
- `panda_pick_place_scene.xml` writes the target position through
  `model.body_pos[target_zone]` — the body must therefore not sit under
  a joint whose qpos would override that write.
- 500 k timesteps is the minimum that has produced meaningful pushing
  behavior in this workspace; expect to train longer (1–2 M steps) or
  retune reward weights if the policy fails to converge.
