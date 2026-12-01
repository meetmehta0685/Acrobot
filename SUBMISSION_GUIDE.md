# Acrobot RL Comparison: Submission and Presentation Guide

Author: Meet Mehta

This document is the one file to read before the submission. It explains the
project, shows the code that matters, shows real output produced by running the
code, and gives a presentation plan with likely viva questions.

Every number in this document comes from either the stored raw run records in
`results/study/` or a command that was run on 26 October 2026 while writing this
guide. Nothing is estimated.

---

## 1. What to present (10-minute plan)

| Time | What you show | What you say |
|---|---|---|
| 0:00–1:00 | `results/study/demos/ppo_demo.gif` | The problem: Acrobot, swing the tip above the line. |
| 1:00–2:30 | Section 3 of this doc | Three algorithms, three different ideas. |
| 2:30–5:00 | `agents/q_learning.py`, `agents/dqn.py`, `agents/ppo.py` | One update rule each. Do not scroll the whole file. |
| 5:00–6:00 | Section 4 (fairness) | Same 100,000 interactions, tuned on separate seeds, 5 test seeds. |
| 6:00–8:30 | `learning_curves.png`, `seed_stability.png`, results table | PPO solves on all 5 seeds. DQN is unstable. Q-Learning does not solve. |
| 8:30–9:30 | Live terminal: tests, then the PPO demo window | The code runs and is tested. |
| 9:30–10:00 | Section 8 (limitations) | Results are conditional on this budget and search space. |

**Open these before you start.**

1. This file (`SUBMISSION_GUIDE.md`).
2. `results/study/figures/learning_curves.png`
3. `results/study/figures/seed_stability.png`
4. `results/study/figures/ablations.png`
5. `results/study/figures/hyperparameter_sweeps.png`
6. `results/study/demos/ppo_demo.gif`, `dqn_demo.gif`, `q_learning_demo.gif` (backup if the live window fails)
7. `results/study/videos/acrobot_algorithm_comparison.mp4` (side-by-side video)
8. A terminal in the project folder.

---

## 2. The project in one paragraph

This project implements three reinforcement-learning algorithms from scratch,
tabular **Q-Learning**, **Deep Q-Network (DQN)**, and **Proximal Policy
Optimization (PPO)**, and compares them on Gymnasium's `Acrobot-v1` task. No RL
library (Stable-Baselines3, RLlib, CleanRL) is used. Gymnasium supplies only the
environment, NumPy is used for the table and analysis, and PyTorch is used for
the neural networks. Every algorithm gets the same budget of **100,000
environment interactions**, hyperparameters are tuned on separate seeds, and the
final comparison uses **5 fresh seeds** evaluated with the same greedy protocol.
Under this budget, **PPO is the only algorithm that reliably solves the task**.

---

## 3. The environment: Acrobot-v1

Acrobot is a two-link pendulum hanging from a fixed joint. Only the joint
between the two links (the "elbow") has a motor. The goal is to swing the free
end above a target height. Because the shoulder has no motor, the agent has to
build momentum by pumping back and forth. This is called an *underactuated*
system.

| Part | Value |
|---|---|
| Observation | 6 continuous numbers: `cos θ1, sin θ1, cos θ2, sin θ2, θ̇1, θ̇2` |
| Actions | 3 discrete: torque `-1`, `0`, `+1` on the elbow |
| Reward | `-1` every step, `0` on the step that reaches the goal |
| Episode end | `terminated` when the tip crosses the line; `truncated` after 500 steps |
| Return | Equals minus the episode length. **-80 is good, -500 is total failure.** |
| "Solved" | Mean evaluation return of at least -100 |

**Terminated versus truncated.** This distinction appears in every algorithm.
When the episode *terminates*, the goal was reached and there is no future
reward, so the target uses no next-state value. When it is *truncated* at 500
steps, the task was not over, the clock just ran out, so the algorithm still
bootstraps from the next state's value. Treating truncation as a terminal state
is a common bug that biases value estimates.

**Real output: environment check** (`python scripts/smoke_test.py`)

```text
Observation space: Box([ -1.        -1.        -1.        -1.       -12.566371 -28.274334], [ 1.        1.        1.        1.       12.566371 28.274334], (6,), float32)
Action space: Discrete(3)
Observation shape: (6,)
Number of actions: 3
10 random actions completed; reward=-10.0
```

---

## 4. The three algorithms, with code

### 4.1 Tabular Q-Learning (`agents/q_learning.py`)

**Idea.** Keep a table `Q[state, action]` that estimates the total future reward
of taking an action in a state. After every step, move the table entry a little
toward a better estimate.

**Update rule (Bellman / temporal-difference update):**

```
Q(s,a) ← Q(s,a) + α [ r + γ · max_a' Q(s',a') − Q(s,a) ]
```

- `α` (learning rate) = how big a step to take.
- `γ` (discount) = how much future rewards count.
- The bracket is the **TD error**: target minus current guess.

**Problem.** A table needs a finite number of states, but Acrobot's observations
are continuous. So `utils/discretizer.py` chops each of the 6 numbers into bins.
With bins `(8, 8, 8, 8, 10, 10)` the table has 8·8·8·8·10·10·3 = **1,228,800
entries**. With only 100,000 interactions, the agent cannot visit most of them.
This is the main reason Q-Learning struggles.

Discretizer (continuous observation → table index):

```python
LOW = np.array([-1.0, -1.0, -1.0, -1.0, -4 * np.pi, -9 * np.pi])
HIGH = np.array([1.0, 1.0, 1.0, 1.0, 4 * np.pi, 9 * np.pi])

def encode(self, observation: np.ndarray) -> tuple[int, ...]:
    observation = np.asarray(observation, dtype=np.float64)
    indices = np.floor((observation - self.LOW) / self._width).astype(int)
    indices = np.clip(indices, 0, np.asarray(self.bins) - 1)
    return tuple(indices.tolist())
```

The core update (this is the slide to show):

```python
def update(self, observation, action, reward, next_observation, terminated) -> float:
    """Apply Q(s,a) <- Q(s,a) + alpha [r + gamma max Q(s',a') - Q]."""
    state = self.discretizer.encode(observation)
    next_state = self.discretizer.encode(next_observation)
    current = float(self.q_table[state + (action,)])
    bootstrap = 0.0 if terminated else float(self.q_table[next_state].max())
    target = reward + self.config.gamma * bootstrap
    td_error = target - current
    self.q_table[state + (action,)] = current + self.config.learning_rate * td_error
    return td_error
```

Point at `0.0 if terminated`. Only true termination removes the future value.

**Exploration (ε-greedy).** With probability ε pick a random action, otherwise
pick the best one in the table. ε decays linearly from 1.0 to 0.05:

```python
def epsilon(self, environment_steps: int) -> float:
    fraction = min(environment_steps / max(self.config.epsilon_decay_steps, 1), 1.0)
    return self.config.epsilon_start + fraction * (
        self.config.epsilon_min - self.config.epsilon_start
    )
```

### 4.2 Deep Q-Network (`agents/dqn.py`)

**Idea.** Replace the table with a neural network `Q_θ(s)` that takes the 6
continuous numbers and outputs 3 Q-values, one per action. No discretization is
needed, and similar states share what they learn.

**Loss:**

```
target y = r + γ · (1 − terminated) · max_a' Q_target(s', a')
loss     = Huber( Q_online(s, a) − y )
```

Two tricks make this stable:

1. **Replay buffer** (`utils/replay_buffer.py`). Store transitions and train on
   random mini-batches. This breaks the correlation between consecutive steps.
2. **Target network.** A frozen copy of the network computes the target `y`. It
   is copied from the online network every 1,000 steps, so the target does not
   move every time the network updates.

Network (two hidden layers of 128 with ReLU):

```python
def make_mlp(input_dim: int, output_dim: int, hidden_sizes: tuple[int, ...]) -> nn.Sequential:
    layers: list[nn.Module] = []
    previous = input_dim
    for size in hidden_sizes:
        layers.extend((nn.Linear(previous, size), nn.ReLU()))
        previous = size
    layers.append(nn.Linear(previous, output_dim))
    return nn.Sequential(*layers)
```

The core learning step (the slide to show):

```python
def learn(self, batch: ReplayBatch) -> float:
    observations = torch.as_tensor(batch.observations, device=self.device)
    actions = torch.as_tensor(batch.actions, device=self.device).unsqueeze(1)
    rewards = torch.as_tensor(batch.rewards, device=self.device)
    next_observations = torch.as_tensor(batch.next_observations, device=self.device)
    terminated = torch.as_tensor(batch.terminated, device=self.device)

    predicted = self.online(observations).gather(1, actions).squeeze(1)
    with torch.no_grad():
        bootstrap_network = self.target if self.config.use_target_network else self.online
        next_values = bootstrap_network(next_observations).max(dim=1).values
        targets = rewards + self.config.gamma * (1.0 - terminated) * next_values
    loss = nn.functional.smooth_l1_loss(predicted, targets)
    self.optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(self.online.parameters(), self.config.gradient_clip)
    self.optimizer.step()
    return float(loss.item())
```

- `gather(1, actions)` picks the Q-value of the action that was actually taken.
- `torch.no_grad()` means no gradient flows through the target.
- `smooth_l1_loss` is the Huber loss, which is less sensitive to large errors than squared error.
- `use_target_network` is the switch used in the ablation experiment.

Replay buffer (circular array that overwrites the oldest transition):

```python
def add(self, observation, action, reward, next_observation, terminated) -> None:
    index = self.position
    self.observations[index] = observation
    ...
    self.position = (self.position + 1) % self.capacity
    self.size = min(self.size + 1, self.capacity)

def sample(self, batch_size: int) -> ReplayBatch:
    indices = self.rng.choice(self.size, size=batch_size, replace=False)
    ...
```

### 4.3 Proximal Policy Optimization (`agents/ppo.py`)

**Idea.** Instead of learning action values and picking the max, PPO learns the
**policy directly**: a network (the *actor*) outputs a probability for each
action. A second network (the *critic*) estimates how good a state is, `V(s)`.
PPO collects a batch of fresh experience with the current policy, then improves
the policy, but **limits how far it can move in one update** so learning does
not collapse.

```python
class ActorCritic(nn.Module):
    def __init__(self, observation_dim, action_count, hidden_sizes):
        super().__init__()
        self.actor = make_mlp(observation_dim, action_count, hidden_sizes)
        self.critic = make_mlp(observation_dim, 1, hidden_sizes)

    def distribution(self, observations: torch.Tensor) -> Categorical:
        return Categorical(logits=self.actor(observations))
```

**Step 1. Advantage with GAE.** The *advantage* says how much better an action
was than the critic expected.

```
δ_t = r_t + γ · (1 − terminated_t) · V(s_{t+1}) − V(s_t)
A_t = δ_t + γλ · (1 − done_t) · A_{t+1}
```

`λ = 0.95` blends short-term and long-term estimates. Note two different masks.
`terminated` removes the next value only for real goal states. `done` (terminated
or truncated) stops the sum from leaking across an episode reset.

```python
def compute_gae(rewards, values, next_values, terminated, episode_done, gamma, gae_lambda):
    """Compute GAE, bootstrapping truncations but not crossing episode resets."""
    advantages = np.zeros_like(rewards, dtype=np.float32)
    gae = 0.0
    for index in reversed(range(len(rewards))):
        delta = rewards[index] + gamma * (1.0 - terminated[index]) * next_values[index] - values[index]
        gae = delta + gamma * gae_lambda * (1.0 - episode_done[index]) * gae
        advantages[index] = gae
    return advantages, advantages + values
```

**Step 2. Clipped objective.** The probability ratio compares the new policy to
the one that collected the data:

```
ratio = π_new(a|s) / π_old(a|s)
L_policy = − mean( min( ratio · A,  clip(ratio, 1−ε, 1+ε) · A ) )
L_total  = L_policy + 0.5 · L_value − c_entropy · entropy
```

If an update tries to change an action's probability by more than ±ε (0.3 after
tuning), the clip removes the incentive to go further.

```python
ratio = (new_log_probs - old_log_probs[indices]).exp()
unclipped = ratio * advantages[indices]
if self.config.use_clipping:
    clipped = torch.clamp(
        ratio, 1.0 - self.config.clip_ratio, 1.0 + self.config.clip_ratio
    ) * advantages[indices]
    policy_loss = -torch.minimum(unclipped, clipped).mean()
else:
    policy_loss = -unclipped.mean()
value_loss = nn.functional.mse_loss(self.network.value(observations[indices]), returns[indices])
entropy = distribution.entropy().mean()
loss = (
    policy_loss + self.config.value_coefficient * value_loss
    - self.config.entropy_coefficient * entropy
)
```

The ratio is computed as `exp(log π_new − log π_old)` for numerical stability.
`use_clipping` is the switch used in the ablation experiment.

### 4.4 Side-by-side comparison

| | Q-Learning | DQN | PPO |
|---|---|---|---|
| What it learns | Table of Q(s,a) | Network Q_θ(s,a) | Policy π_θ(a\|s) and value V(s) |
| Handles continuous state | Only by binning | Yes | Yes |
| Data use | Each step once, then discarded | Replayed many times (off-policy) | Fresh batch, reused for 10 epochs, then discarded (on-policy) |
| Exploration | ε-greedy | ε-greedy | Sampling from the stochastic policy |
| Stabiliser | None | Replay + target network + Huber + grad clip | Ratio clipping + GAE + advantage normalisation |
| Main weakness here | Huge, mostly unvisited table | Unstable, can forget a good policy | Slower per step (more compute per sample) |

---

## 5. How the training loop works

All three loops have the same shape. Here is the Q-Learning loop
(`training/train_q_learning.py`), which is the easiest to read:

```python
while steps < common.interaction_budget:
    observation, _ = env.reset(seed=common.seed + episode)
    terminated = truncated = False
    while not (terminated or truncated) and steps < common.interaction_budget:
        epsilon = agent.epsilon(steps)
        action = agent.act(observation, epsilon)
        next_observation, reward, terminated, truncated, _ = env.step(action)
        td_errors.append(agent.update(observation, action, reward, next_observation, terminated))
        observation = next_observation
        steps += 1
```

The loop counts **environment interactions** (`steps`), not episodes. DQN adds a
replay buffer and learns every 4 steps. PPO collects a rollout of 1,024 steps,
computes GAE, then runs 10 epochs of mini-batch updates.

**Reproducibility.** `utils/seed.py` seeds Python, NumPy, and PyTorch, and the
loops seed the environment and its action space.

**Evaluation** (`evaluation/evaluate.py`) is the same for all three: no
exploration, fixed reset seeds, and a separate environment from training.

```python
for episode in range(common.eval_episodes):
    observation, _ = env.reset(seed=10_000 + common.seed + episode)
    ...
    records.append({..., "success": int(terminated)})
```

---

## 6. Experimental design (why the comparison is fair)

Configured in `configs/study.yaml`. Tuned values in `configs/tuned.yaml`.

1. **Equal budget in interactions, not episodes.** A better agent finishes
   episodes faster, so equal episode counts would give it less data. Each run
   gets exactly 100,000 environment steps.
2. **Tuning on separate seeds.** 6 random-search trials per method, on tuning
   seeds 100, 101, 102, 25,000 steps each. The final seeds 0–4 are never used
   for tuning.
3. **Same evaluation protocol.** Every 5,000 steps, each agent plays 10 fixed
   held-out episodes with no exploration.
4. **Robust statistics.** Results are summarised by the **interquartile mean
   (IQM)**, the mean of the middle 50% of runs, with a 95% bootstrap confidence
   interval (`analysis/stats.py`). IQM is less affected by one lucky or unlucky
   seed than the mean.
5. **Sensitivity sweeps.** One hyperparameter per method is varied over 3 seeds.
6. **Ablations.** Remove the DQN target network and the PPO clipping to check
   that those components matter.

Tuned hyperparameters (`configs/tuned.yaml`):

| Method | Selected values |
|---|---|
| Q-Learning | α = 0.1, γ = 0.995, ε decay = 75,000 steps, bins = (8,8,8,8,10,10) |
| DQN | lr = 3e-4, batch = 32, target sync = 1,000, ε decay = 50,000 |
| PPO | lr = 1e-3, clip = 0.3, rollout = 1,024, entropy coef = 0.0 |

In total the study stored 111 runs (tuning, main, sweeps, ablations) as raw
JSON/CSV in `results/study/`.

---

## 7. Results

### 7.1 Main table

From `results/study/tables/main_summary.md`, generated from the raw run files.

| Algorithm | Seeds | Final return IQM | 95% CI | Success IQM | Median steps to solve | Failed seeds | Mean training time |
|---|---:|---:|---:|---:|---:|---:|---:|
| **PPO** | 5 | **-81.7** | (-87.5, -74.4) | **100%** | **15,000** | **0%** | 30.5 s |
| DQN | 5 | -434.7 | (-500.0, -192.2) | 24% | 65,000 | 20% | 18.8 s |
| Q-Learning | 5 | -480.5 | (-496.5, -430.6) | 17% | Not solved | 100% | **6.6 s** |

How to read it. Return is minus the number of steps, so PPO swings up in about
82 steps on average, while Q-Learning usually runs out the full 500 steps.

### 7.2 Per-seed final results (raw, from `results/study/main/*.json`)

| Seed | Q-Learning return / success | DQN return / success | PPO return / success |
|---|---|---|---|
| 0 | -470.0 / 20% | -424.4 / 30% | -81.8 / 100% |
| 1 | -500.0 / 0% | -383.1 / 40% | -80.4 / 100% |
| 2 | -482.5 / 20% | -500.0 / 0% | -71.8 / 100% |
| 3 | -413.7 / 60% | -500.0 / 0% | -89.5 / 100% |
| 4 | -488.3 / 10% | -110.4 / 100% | -83.0 / 100% |

PPO is consistent on every seed. DQN ranges from nearly solved (seed 4) to total
failure (seeds 2 and 3). DQN seed 2 reached the solved threshold at 70,000 steps
and then lost it by 100,000 steps. That is the instability shown in the
learning curve.

### 7.3 Learning curves

![Learning curves](results/study/figures/learning_curves.png)

**What to say.** PPO (green) crosses the -100 "solved" line at about 15,000
interactions and stays there with a narrow band across seeds. DQN (orange) rises
early but oscillates heavily, with a wide band, meaning seeds disagree. Q-Learning
(blue) improves slowly and never reaches the line.

### 7.4 Seed stability

![Seed stability](results/study/figures/seed_stability.png)

Each dot is one seed. PPO's five dots sit together above the line. DQN's are
spread from -500 to -110. This is the "reliability" argument.

### 7.5 Ablations: do the stabilisers matter?

![Ablations](results/study/figures/ablations.png)

Final return over 3 seeds at 50,000 steps (raw from `results/study/ablation/`):

| Variant | Final returns per seed | Mean |
|---|---|---:|
| DQN without target network | -500.0, -500.0, -500.0 | -500.0 |
| PPO without clipping | -500.0, -500.0, -124.1 | -374.7 |
| PPO with clipping (sweep, clip 0.2) | -92.4, -84.0, -97.9 | -91.4 |

Removing the target network made DQN fail on all seeds. Removing clipping made
PPO unstable, and it lost a good policy late in training. This is direct
evidence that the stabilising components do real work.

### 7.6 Hyperparameter sensitivity

![Sweeps](results/study/figures/hyperparameter_sweeps.png)

Mean final return over 3 seeds at 50,000 steps (raw from `results/study/sweep/`):

| Q-Learning bins | Mean | DQN target sync | Mean | PPO clip | Mean |
|---|---:|---|---:|---|---:|
| 4,4,4,4,6,6 | **-336.7** | 100 | -500.0 | 0.05 | -87.4 |
| 6,6,6,6,8,8 | -449.5 | 500 | -500.0 | 0.1 | -88.1 |
| 8,8,8,8,10,10 | -445.7 | 1,000 | **-377.0** | 0.2 | -91.4 |
| 10,10,10,10,12,12 | -475.8 | 5,000 | -494.0 | 0.3 | **-81.3** |

Three findings worth saying out loud.

- **Q-Learning did better with *fewer* bins** at 50,000 steps. A smaller table
  gets visited more often, so it learns faster even though it is less precise.
  This is the bias–variance trade-off of discretisation. It also shows the
  tuning (done at 25,000 steps) did not pick the best bin setting for longer runs.
- **DQN is very sensitive** to target sync frequency. Only 1,000 worked at all.
- **PPO is robust.** Every clip value from 0.05 to 0.3 solved the task.

### 7.7 Computational cost

![Compute](results/study/figures/computational_efficiency.png)

Q-Learning is fastest in wall-clock time (6.6 s per run) because a table lookup
is cheap. PPO is slowest (30.5 s) because it runs 10 epochs of updates per
rollout. In *sample* efficiency, the thing this study compares, PPO is best.

### 7.8 Demonstrations

The best seed of each method, rendered from the saved checkpoints by
`python run_study.py demos`:

| PPO | DQN | Q-Learning |
|---|---|---|
| ![PPO](results/study/demos/ppo_demo.gif) | ![DQN](results/study/demos/dqn_demo.gif) | ![Q](results/study/demos/q_learning_demo.gif) |

---

## 8. Proof that the code runs (real terminal output)

### 8.1 Test suite

Command: `uv run --extra dev python -m pytest -v`

```text
tests/test_ablations.py::test_dqn_without_target_network_can_update PASSED [  7%]
tests/test_ablations.py::test_ppo_without_clipping_can_update PASSED     [ 14%]
tests/test_discretizer.py::test_discretizer_maps_bounds_and_clips PASSED [ 21%]
tests/test_discretizer.py::test_discretizer_rejects_wrong_shape PASSED   [ 28%]
tests/test_dqn.py::test_dqn_learning_step_changes_parameters PASSED      [ 35%]
tests/test_ppo.py::test_gae_masks_terminal_and_episode_boundary PASSED   [ 42%]
tests/test_ppo.py::test_ppo_update_runs_and_is_finite PASSED             [ 50%]
tests/test_q_learning.py::test_q_learning_bellman_update_and_terminal_mask PASSED [ 57%]
tests/test_replay_buffer.py::test_replay_buffer_overwrites_oldest_transition PASSED [ 64%]
tests/test_study_runner.py::test_run_key_is_stable_and_sensitive_to_configuration PASSED [ 71%]
tests/test_study_runner.py::test_periodic_evaluation_and_training_are_reproducible PASSED [ 78%]
tests/test_study_stats.py::test_iqm_uses_middle_half_and_fractional_boundaries PASSED [ 85%]
tests/test_study_stats.py::test_bootstrap_interval_is_reproducible_and_ordered PASSED [ 92%]
tests/test_training_integration.py::test_short_training_runs_for_all_algorithms PASSED [100%]
======================== 14 passed, 1 warning in 1.91s =========================
```

The tests check the maths directly: the Bellman update and terminal mask, the
GAE masks at terminal and episode boundaries, the replay buffer overwrite, the
discretizer bounds, the IQM and bootstrap statistics, and reproducibility.
The single warning is PyTorch noting that one Apple-GPU (MPS) operation has no
deterministic version. It does not affect correctness.

### 8.2 Short live training run

Command: `uv run python main.py train --algorithm all --budget 30000 --seed 123 --eval-episodes 10`

This uses the default parameters in `config.py`, not the tuned ones, and only
30,000 steps. It took about 1 minute 40 seconds on this Mac.

```text
Training q_learning for 30,000 environment interactions...
Training dqn for 30,000 environment interactions...
Training ppo for 30,000 environment interactions...
 algorithm  mean_return  median_return  return_std  success_rate  average_steps  seeds  mean_training_seconds  environment_interactions
       dqn       -500.0         -500.0    0.000000           0.0          500.0      1              18.501545                     30000
       ppo       -289.2         -297.0  222.288001           0.5          289.7      1              71.403376                     30000
q_learning       -470.1         -494.5   38.211255           0.5          470.6      1               1.147550                     30000
```

Even this short untuned run shows the same ordering trend: PPO is already
reaching the goal in half the episodes. It writes plots to `results/plots/latest_*.png`.

### 8.3 Regenerating every figure from raw data

Command: `uv run python run_study.py analyse`

```text
Wrote .../results/study/figures/learning_curves.png
Wrote .../results/study/figures/seed_stability.png
Wrote .../results/study/figures/hyperparameter_sweeps.png
Wrote .../results/study/figures/ablations.png
Wrote .../results/study/figures/computational_efficiency.png
Wrote .../results/study/tables/main_summary.csv
Wrote .../results/study/tables/main_summary.md
Wrote .../results/study/demos/q_learning_demo.gif
Wrote .../results/study/demos/dqn_demo.gif
Wrote .../results/study/demos/ppo_demo.gif
```

After running it, the PNGs, CSV, and Markdown table were byte-identical to the
committed versions (checked with `git status`). That proves the figures come
from the stored data and are reproducible.

### 8.4 Evaluating a saved checkpoint

Command: `uv run python main.py evaluate --algorithm ppo --seed 0`

```text
algorithm  mean_return  median_return  return_std  success_rate  average_steps  seeds
      ppo       -91.45          -86.5   23.059363           1.0          92.45      1
```

---

## 9. Live demo commands (and which ones to avoid)

**Safe live demo.** This opens a window and plays the best PPO seed from the study:

```bash
uv run python run_study.py demo --method ppo
```

**Also safe:** `uv run python main.py demo --algorithm ppo --seed 0`

**Avoid in front of the examiner.** The README suggests `--seed 7`, but the
checkpoints in `results/models/` for seeds 7 and 42 are not the study models and
are undertrained. Measured today, PPO seed 7 and seed 42 both score -500 with 0% success.
Use the `run_study.py demo` command above or seed 0.

Measured results of the quick checkpoints in `results/models/` (20 evaluation episodes each):

| Checkpoint | Q-Learning | DQN | PPO |
|---|---|---|---|
| seed 0 | -485.0 | -500.0 | **-91.5 (100%)** |
| seed 7 | -482.8 | -500.0 | -500.0 |
| seed 42 | -497.5 | -500.0 | -500.0 |

If the Pygame window does not open on the projector, show the GIFs or
`results/study/videos/acrobot_algorithm_comparison.mp4` instead.

**Do not** run `run_study.py all` live. It re-runs all 111 runs.

**Do not** type plain `uv run pytest`. The `.venv` was created when the project
lived in `Documents/ChatGPT/Acrobot`, so the `pytest` launcher script points at
that old path and fails with "Failed to spawn". `python -m pytest` works.

---

## 10. Why PPO won here (the explanation to give)

1. **Representation.** Q-Learning's table has 1.2 million cells. 100,000 steps
   cannot fill it, so most states the agent sees have never been updated. DQN and
   PPO use networks that generalise between nearby states.
2. **Stability.** DQN's target `max Q(s',a')` uses its own estimates, which can
   overestimate and feed back on themselves. Its curve shows it learns, then
   forgets. PPO's clipping keeps each update small, so a good policy is not
   thrown away.
3. **Exploration.** Acrobot needs a consistent pumping rhythm. PPO's stochastic
   policy explores smoothly around its current behaviour, while ε-greedy injects
   purely random actions that break the rhythm.
4. **Sparse-looking reward.** Every step is -1 until success. GAE propagates the
   success signal back through many steps efficiently.

---

## 11. Limitations (say these before the examiner does)

- Results hold for **this** budget (100k), search space, and these 5 seeds. With
  more steps or a larger tuning search, DQN would likely improve. This is not a
  universal ranking.
- Tuning used only 6 trials per method at 25,000 steps. The Q-Learning sweep
  shows coarser bins would have been better at 50,000 steps.
- 5 seeds is a small sample, which is why the confidence intervals are wide for
  DQN.
- Only vanilla DQN was tested. Double DQN or Dueling DQN would address
  overestimation.
- Evaluation uses 10 episodes per checkpoint, so a success rate moves in steps
  of 10%.

---

## 12. Likely viva questions with short answers

**Why compare by interactions and not episodes?**
A better agent ends episodes sooner, so it would get fewer samples per episode
budget. Interactions are the true cost of data.

**What is the difference between terminated and truncated?**
Terminated means the goal was reached, so the future value is zero. Truncated
means the 500-step limit hit, so the state still has a future, and we bootstrap.
See `bootstrap = 0.0 if terminated else ...` in Q-Learning and
`(1.0 - terminated)` in DQN and GAE.

**Why does DQN need a target network?**
Without it, the target moves every time the network updates, so the network
chases itself. The ablation shows DQN fails on all 3 seeds without it.

**Why Huber loss instead of MSE in DQN?**
Huber is quadratic for small errors and linear for large ones, so a single
large TD error does not produce a huge gradient.

**What is on-policy versus off-policy?**
Off-policy (Q-Learning, DQN) can learn from data collected by any policy, which
is why replay works. On-policy (PPO) needs data from the current policy, so it
throws each rollout away after updating.

**What does the PPO clip actually do?**
It removes the gradient incentive once the probability ratio leaves
[1−ε, 1+ε], so one batch cannot push the policy too far.

**What is GAE's λ?**
λ = 0 uses one-step TD (low variance, more bias). λ = 1 uses the full Monte
Carlo return (no bias, high variance). 0.95 is a balance.

**Why normalise advantages?**
It keeps the policy-loss scale constant across batches, so the learning rate
behaves consistently.

**Why IQM instead of mean?**
With 5 seeds, one outlier changes the mean a lot. IQM drops the top and bottom
quarter.

**Why is Q-Learning the fastest in seconds but worst in results?**
A table update is a few arithmetic operations, but the table generalises
nothing, so it needs far more data.

**Did you use any RL library?**
No. All three algorithms are in `agents/`, written with NumPy and PyTorch.
Gymnasium provides only the environment.

**How do you know the results are not made up?**
Every figure and table is generated by `run_study.py analyse` from raw JSON/CSV
records in `results/study/`. Re-running it reproduces identical files.

---

## 13. Repository map

```text
agents/            q_learning.py, dqn.py, ppo.py   ← the three algorithms
training/          training loops for the simple CLI
utils/             discretizer, replay buffer, seeding, plotting
evaluation/        shared greedy evaluation and summary metrics
experiments/       study runner, tuning, run matrix, result storage
analysis/          IQM/bootstrap stats, figures, tables, GIF demos
configs/           study.yaml (design), tuned.yaml (chosen hyperparameters)
results/study/     raw records, figures, tables, demos, videos, checkpoints
tests/             14 tests for maths and integration
config.py          default hyperparameters
main.py            simple CLI: train / compare / evaluate / demo
run_study.py       full study CLI: tune / matrix / analyse / demo
paper/             LaTeX research paper
```

## 14. Command cheat sheet

```bash
uv sync --locked --extra dev                       # install
uv run python scripts/smoke_test.py                # check environment
uv run --extra dev python -m pytest -v            # 14 tests
uv run python run_study.py analyse                 # rebuild figures/tables from raw data
uv run python run_study.py demo --method ppo       # live PPO window
uv run python main.py evaluate --algorithm ppo --seed 0
uv run python main.py train --algorithm all --budget 30000 --seed 123 --eval-episodes 10
```

---

## 15. The notebook: `colab/acrobot_colab.ipynb`

This is the only notebook in the project, and it is the one to explain. It packs
all three algorithms, training, evaluation, and plotting into one runnable file,
so it works on Google Colab with no repository checkout. It is a simplified
companion to the main code, not the source of the study results. Its
hyperparameters are fixed defaults, not the tuned values in `configs/tuned.yaml`.

**How to use it in the presentation.** Use it to walk through the code top to
bottom, then show its saved output. Do not re-run the training cell live,
because it takes about 5 minutes.

| Cell | What it contains | What to say |
|---|---|---|
| 1. Problem and design | Markdown | Observations, actions, reward, equal-budget fairness. |
| 2. Implementation | The full code (about 500 lines) | Scroll to `Discretizer`, `QLearning.update`, `ReplayBuffer`, `DQN.learn`, `ActorCritic`, `generalized_advantage_estimation`, `PPO.update`. Same equations as Section 4. |
| 3. Configuration | `BUDGET = 100000`, `SEEDS = [0]`, `EVALUATION_EPISODES = 10` | One seed, full budget. |
| 4. Verify maths | `smoke_test()` | Checks the environment shapes and that GAE masks the terminal step. |
| 5. Train and compare | `run_comparison(...)` | Trains all three, evaluates greedily, saves CSVs and checkpoints. |
| 6. Raw evidence | Summary table and plot read back from disk | Results come from the saved files. |

**Saved output** (run on 26 October 2026, 100,000 interactions, seed 0, 10 evaluation episodes)

```text
Smoke test passed: observation=(6,), actions=3, GAE terminal mask correct

Evaluation summary (actual run data):
            mean_return  median_return  return_std  success_rate  mean_steps  training_seconds  seeds
algorithm
dqn              -500.0         -500.0    0.000000           0.0       500.0         87.535905      1
ppo               -82.2          -84.0    7.192589           1.0        83.2        219.230252      1
q_learning       -380.2         -391.0   89.209865           0.8       381.0          3.217285      1
```

![Notebook comparison](results/notebook_demo/comparison.png)

**What to say about it.**

- PPO solves the task (-82.2, 100% success). This matches the main study's
  -81.7 even though the notebook is a separate implementation with untuned
  settings.
- In the left plot, DQN's *training* return rises to about -170, but its greedy
  *evaluation* return is -500. A small change in Q-values can flip the greedy
  action in many states, so the final policy stops pumping. This is the same
  instability the main study shows across seeds.
- Q-Learning reached 80% success on this seed, better than its study average of
  17%. One seed is not evidence. That is why the main study uses 5 seeds and IQM.

**If asked why the notebook differs from the main code.** It is a portable,
single-file version for Colab. The main study used the modular code in
`agents/` with tuned hyperparameters, 5 seeds, and periodic evaluation.
