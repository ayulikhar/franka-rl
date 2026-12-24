# 🤖 Franka RL: Learning Robotic Manipulation with PPO in MuJoCo

[![Live 3D viewer](https://img.shields.io/badge/3D_viewer-open_in_browser-2563d9?style=for-the-badge)](https://ayulikhar.github.io/franka-rl/)

The viewer replays recorded MuJoCo runs of an **earlier** policy (39% success over 100 episodes), trained before the fingertip and hand-orientation fixes. It lets you orbit the scene and pose the arm.

**Latest result:** 51% success on 100 unseen starts with PPO after about 2 million steps ([details](results/ppo_2M/README.md)).

> **A research-oriented reinforcement learning pipeline for training a Franka Panda robot to perform planar object-pushing manipulation in MuJoCo.**

<p align="center">
  <img src="panda.png" width="720">
</p>

<p align="center">
  <b>MuJoCo</b> · <b>Franka Panda</b> · <b>Reinforcement Learning</b> · <b>PPO</b> · <b>Gymnasium</b> · <b>Stable-Baselines3</b> · <b>Inverse Kinematics</b>
</p>

---

## Overview

Can a robot learn to manipulate an object without being explicitly programmed with a trajectory?

This project explores that question through a custom reinforcement learning environment for the **Franka Panda** arm.

The robot is placed in a MuJoCo simulation with a movable cube and a randomized target region. Instead of prescribing a sequence of joint trajectories, a **Proximal Policy Optimization (PPO)** agent learns a control policy from interaction with the environment.

At every step, the learned policy commands a planar end-effector displacement. A lightweight inverse-kinematics layer converts this desired Cartesian motion into joint targets, while MuJoCo handles the underlying robot dynamics and contact simulation.

The result is an end-to-end pipeline:

```text
┌───────────────────────┐
│   Randomized Task     │
│ Cube + Target Region  │
└──────────┬────────────┘
           │
           ▼
┌───────────────────────┐
│   MuJoCo Simulation   │
│   Franka Panda Arm    │
└──────────┬────────────┘
           │
           ▼
┌───────────────────────┐
│ Observation Space     │
│ • cube → target       │
│ • EE → cube           │
│ • arm configuration   │
└──────────┬────────────┘
           │
           ▼
┌───────────────────────┐
│      PPO Policy       │
│     MLP Actor-Critic  │
└──────────┬────────────┘
           │
           ▼
┌───────────────────────┐
│ Cartesian Action      │
│ Δx, Δy                │
└──────────┬────────────┘
           │
           ▼
┌───────────────────────┐
│ Inverse Kinematics    │
│ Cartesian → Joint     │
└──────────┬────────────┘
           │
           ▼
┌───────────────────────┐
│ MuJoCo Physics Step   │
└──────────┬────────────┘
           │
           └──────────────► Reward / Next Observation
```

---

## 🎯 Task

The task is deliberately simple: **push a cube to a randomly positioned target region.**

At the beginning of each episode:

* The cube position is randomized within the workspace.
* The target position is randomized independently.
* The target is constrained to maintain a minimum distance from the cube.
* The robot is initialized at a valid approach configuration.
* The end-effector is positioned behind the cube relative to the cube–target direction.

The agent then learns to move the end-effector so that the cube is pushed toward the target.

### Success condition

An episode is considered successful when the cube reaches the target region while remaining on the table.

The environment additionally tracks:

* cube-to-target distance
* end-effector-to-cube distance
* cube displacement / lift
* whether the cube has fallen
* whether the cube has been excessively lifted
* task success

This makes the environment useful not only for training but also for **quantitative policy evaluation**.

---

## 🧠 Why Cartesian Actions?

Rather than asking PPO to directly predict all robot joint positions, the policy operates in a lower-dimensional task space:

```text
Action = [Δx, Δy]
```

The action specifies the desired planar movement of the end-effector.

A damped iterative inverse-kinematics solver then maps this Cartesian target to joint configuration space.

This separates:

**what the policy wants to do**

from

**how the robot configuration should achieve it.**

That design makes the learning problem substantially smaller while retaining meaningful manipulation behavior.

During each environment step, the current end-effector position is shifted according to the policy action, constrained to the workspace, and converted into joint targets through IK before the MuJoCo simulation advances.

---

## 🔬 Reinforcement Learning Formulation

The environment follows the Gymnasium API and exposes a continuous-control MDP.

### Observation

The observation contains task-relevant geometric information including:

```text
cube → target displacement
end-effector → cube displacement
robot joint configuration
```

The resulting observation vector provides the policy with both **task-space information** and **robot state**.

### Action

A continuous 2D action:

```text
aₜ = [Δx, Δy]
```

with each component clipped to:

```text
[-1, 1]
```

### Reward

The reward encourages the agent to progressively reduce the cube–target distance while discouraging undesirable behavior such as losing the object or lifting it excessively.

This creates a shaped learning signal rather than requiring PPO to discover the entire manipulation strategy from sparse success feedback.

---

## ⚙️ PPO Training

The project uses **Stable-Baselines3 PPO** with an MLP policy.

The current training configuration includes:

| Parameter           |      Value |
| ------------------- | ---------: |
| Policy              |        MLP |
| Algorithm           |        PPO |
| Learning rate       | `3 × 10⁻⁴` |
| Rollout length      |     `2048` |
| Batch size          |       `64` |
| Epochs              |       `10` |
| Discount factor γ   |     `0.99` |
| GAE λ               |     `0.95` |
| Clip range          |      `0.2` |
| Entropy coefficient |     `0.01` |
| Value coefficient   |      `0.5` |
| Max gradient norm   |      `0.5` |

Training uses `VecNormalize` for observation and reward normalization, with configurable parallel environments through `DummyVecEnv` or `SubprocVecEnv`.

---

## 🔁 Training Pipeline

The training system is designed around reproducibility and experiment tracking rather than a single one-off training script.

```text
             ┌──────────────┐
             │ Gymnasium Env│
             └──────┬───────┘
                    │
                    ▼
          ┌───────────────────┐
          │ VecNormalize      │
          │ Obs + Reward Norm │
          └────────┬──────────┘
                   │
                   ▼
          ┌───────────────────┐
          │       PPO         │
          │    MLP Policy     │
          └────────┬──────────┘
                   │
             ┌─────┴─────┐
             ▼           ▼
       Checkpoints    Evaluation
             │           │
             ▼           ▼
       Best Policy   Success Rate
             │        Mean Reward
             │        Episode Length
             ▼
       Final Policy
```

The training script automatically creates directories for:

* TensorBoard logs
* checkpoints
* best-performing models
* evaluation logs
* normalization statistics

It also periodically evaluates the policy and saves the best checkpoint.

---

## 🧪 Evaluation

Training performance alone can be misleading in reinforcement learning.

The repository therefore includes a separate evaluation pipeline that runs a trained policy over multiple independent episodes and reports:

```text
Success Rate
Mean Reward
Reward Standard Deviation
Mean Episode Length
```

Example:

```bash
python evaluate_ppo.py --episodes 20
```

For visual inspection:

```bash
python evaluate_ppo.py --render
```

Stochastic evaluation is also supported:

```bash
python evaluate_ppo.py --stochastic --seed 42
```

The evaluation script uses deterministic actions by default and can restore the corresponding `VecNormalize` statistics used during training.

---

## 🎥 Interactive Simulation

A separate simulation script provides a live MuJoCo viewer for inspecting the learned behavior.

```bash
python simulate_ppo.py
```

The simulator:

* loads the trained PPO policy
* restores observation-normalization statistics
* launches the MuJoCo viewer
* executes the policy in real time
* reports episode rewards and success
* supports deterministic or stochastic execution

This separation between **training**, **evaluation**, and **interactive visualization** makes it easier to inspect failure modes rather than relying solely on training curves.

---

## 🗂️ Repository Structure

```text
franka-rl/
│
├── assets/
│   └── Robot and simulation assets
│
├── controllers/
│   └── Robot control utilities
│
├── docs/
│   └── Project documentation
│
├── models/
│   └── Saved model artifacts
│
├── runs/
│   └── ppo_panda_push/
│       ├── checkpoints/
│       ├── best_model/
│       ├── eval/
│       └── TensorBoard logs
│
├── xml/
│   └── MuJoCo robot / scene definitions
│
├── panda_push_env.py
│   └── Custom Gymnasium manipulation environment
│
├── train_ppo.py
│   └── PPO training + checkpointing + evaluation
│
├── evaluate_ppo.py
│   └── Quantitative policy evaluation
│
├── simulate_ppo.py
│   └── Interactive MuJoCo policy simulation
│
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone

```bash
git clone https://github.com/ayulikhar/franka-rl.git
cd franka-rl
```

### 2. Create an environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -U pip
pip install mujoco
pip install gymnasium
pip install stable-baselines3[extra]
numpy
```

### 4. Train

```bash
python train_ppo.py
```

For a larger experiment:

```bash
python train_ppo.py --total-timesteps 500000
```

Multiple environments can be enabled for parallel rollout collection:

```bash
python train_ppo.py --n-envs 4 --subproc
```

### 5. Evaluate

```bash
python evaluate_ppo.py --episodes 20
```

### 6. Visualize

```bash
python simulate_ppo.py
```

Close the MuJoCo window to terminate the simulation.

---

## 📊 Experimentation

The project is structured to make experimentation with robotic RL algorithms straightforward.

Potential research directions include:

* **Reward shaping** — compare distance-based, sparse, and potential-based rewards.
* **Action-space design** — compare Cartesian, joint-space, and velocity-based actions.
* **Policy architectures** — investigate MLP, recurrent, or history-aware policies.
* **Domain randomization** — vary friction, mass, actuator parameters, and object geometry.
* **Observation ablations** — quantify the effect of removing joint state or geometric features.
* **Curriculum learning** — progressively increase cube–target distance and task difficulty.
* **Robustness evaluation** — test policies under perturbations and randomized dynamics.
* **Sim-to-real transfer** — investigate whether learned manipulation behaviors can transfer to a physical Franka platform.
* **Alternative algorithms** — compare PPO with SAC, TD3, or other continuous-control methods.

The environment is intentionally modular so that the task definition, controller, and learning algorithm can be modified independently.

---

## 🔍 Research Questions

Beyond simply obtaining a successful policy, this project provides a foundation for investigating questions such as:

> **How much task structure should be encoded into the action space before reinforcement learning becomes unnecessarily constrained?**

> **How does the choice of observation representation affect manipulation learning?**

> **How robust is a policy trained in a nominal simulator to changes in dynamics and task geometry?**

> **Can increasingly structured environments reduce sample complexity without sacrificing policy generalization?**

These questions make the environment a useful starting point for further experimentation in **robot learning, manipulation, and sim-to-real research**.

---

## 🛠️ Technical Stack

**Simulation**

* MuJoCo
* Custom robot XML / scene definitions

**Robotics**

* Franka Panda
* Cartesian end-effector control
* Numerical inverse kinematics
* Joint-space actuation

**Reinforcement Learning**

* PPO
* Stable-Baselines3
* Generalized Advantage Estimation
* Vectorized environments
* Observation / reward normalization

**Environment**

* Gymnasium
* Custom continuous-control task

**Experimentation**

* Checkpointing
* Evaluation callbacks
* TensorBoard logging
* Seeded experiments
* Quantitative success metrics

---

## 📈 Current Status

**Status:** 🟢 Active research / experimentation

The current implementation focuses on a controlled planar pushing task as a foundation for progressively more complex manipulation experiments.

The immediate objective is not to make the environment artificially complicated, but to establish a **clean, reproducible RL baseline** that can be systematically extended and evaluated.

---

## 🔮 Roadmap

* [x] Franka Panda MuJoCo environment
* [x] Custom Gymnasium interface
* [x] Cartesian action space
* [x] Numerical IK controller
* [x] Randomized cube / target initialization
* [x] PPO training pipeline
* [x] Vectorized environments
* [x] Observation normalization
* [x] Checkpointing and best-model selection
* [x] Quantitative evaluation
* [x] Interactive MuJoCo visualization
* [ ] Systematic reward ablation
* [ ] Domain randomization
* [ ] Robustness benchmarks
* [ ] Multi-task manipulation
* [ ] Sim-to-real experiments

---

## 📚 Motivation

Robotic manipulation sits at the intersection of **control, perception, dynamics, and learning**.

Classical controllers can provide strong guarantees when the task structure is known. Reinforcement learning, on the other hand, offers a way for policies to discover behaviors through interaction.

This project explores the boundary between the two:

**learning at the decision layer, structured control at the execution layer.**

The PPO agent learns *where to move*.

The IK controller determines *how the robot should configure itself*.

MuJoCo determines *what actually happens*.

That separation provides a compact testbed for studying learned manipulation while retaining enough structure to reason about the resulting behavior.

---

## 👤 Author

**Ayush Likhar**

Engineering student working on **robotics, autonomous systems, reinforcement learning, and robot learning**.

Interested in research at the intersection of:

```text
Robot Learning
     ×
Reinforcement Learning
     ×
Manipulation
     ×
Motion & Control
     ×
Autonomous Systems
```

---

## 📄 License

This project is released under the **Apache License 2.0**.

---

<p align="center">
  <i>Built to make a robot learn the push — one episode at a time.</i> 🤖
</p>
