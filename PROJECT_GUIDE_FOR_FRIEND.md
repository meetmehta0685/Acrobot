# Acrobot RL Comparison — A Friend-Friendly Guide

Repository: [github.com/meetmehta0685/Acrobot](https://github.com/meetmehta0685/Acrobot)

This guide explains what the project does, how the three reinforcement-learning
algorithms differ, which files are important, and how to run the code.

## 1. Project in one minute

The project compares three reinforcement-learning methods on Gymnasium's
`Acrobot-v1` environment:

- **Tabular Q-Learning** — stores action values in a discretized table.
- **DQN** — stores action-value estimates in a neural network.
- **PPO** — directly learns a policy with an actor-critic neural network.

All three agents try to swing a two-link pendulum upward. The comparison gives
each method the same number of environment interactions, evaluates them using
the same protocol, and reports results across multiple random seeds.

The main conclusion is conditional:

> With these implementations, hyperparameters, five final seeds, and a 100,000-interaction budget, PPO was the most reliable method on Acrobot.

This does not mean PPO is always better than Q-Learning or DQN.

## 2. What is Acrobot?

Acrobot is an underactuated two-link pendulum. Only the joint between the two
links can be controlled directly. The agent must build momentum by applying
torques until the free end of the pendulum reaches the target height.

### Environment interface

| Part | Description |
|---|---|
| Observation | Six continuous values: `cos(theta1)`, `sin(theta1)`, `cos(theta2)`, `sin(theta2)`, and two angular velocities |
| Action | Three discrete torques: action `0` = `-1`, action `1` = `0`, action `2` = `+1` |
| Reward | `-1` for each nonterminal step and `0` when the target is reached |
| Goal | Reach the target in as few steps as possible |
| Time limit | 500 steps per episode |

Because the reward is negative, a return closer to zero is better. For example,
`-80` is better than `-400` because the pendulum succeeded much sooner.

The exact environment definition is documented by
[Gymnasium](https://gymnasium.farama.org/main/environments/classic_control/acrobot/).

## 3. The shared reinforcement-learning loop

Every algorithm follows the same broad interaction cycle:

```text
1. Observe the current state.
2. Choose an action.
3. Apply the action in the environment.
4. Receive a reward and the next state.
5. Update the algorithm's knowledge.
6. Repeat until the interaction budget is used.
```

The algorithms differ mainly in what they update:

```text
Q-Learning: update one table entry
DQN:        update neural-network weights representing Q-values
PPO:        update the probability of selecting actions
```

## 4. The most important correctness detail

Gymnasium returns two different episode-ending flags:

```text
terminated = True  → the task actually reached its terminal condition
truncated  = True  → the external time limit ended the episode
```

The project treats them differently:

- After true termination, there is no future task value, so the update does not
  bootstrap from the next state.
- After time-limit truncation, the task itself did not terminate, so the update
  still bootstraps from the next state.

This distinction is handled in the Q-Learning update, DQN targets, and PPO's GAE
calculation. It is tested in:

- [`agents/q_learning.py`](agents/q_learning.py)
- [`agents/dqn.py`](agents/dqn.py)
- [`agents/ppo.py`](agents/ppo.py)
- [`tests/test_q_learning.py`](tests/test_q_learning.py)
- [`tests/test_ppo.py`](tests/test_ppo.py)

## 5. What each algorithm does

### 5.1 Tabular Q-Learning

Q-Learning estimates:

```text
Q(state, action) = expected future return after taking an action in a state
```

Acrobot's state is continuous, but a table needs discrete indices. The project
therefore divides each observation dimension into bins using
[`utils/discretizer.py`](utils/discretizer.py).

The selected configuration uses:

```text
bins = (8, 8, 8, 8, 10, 10)
```

Together with three actions, this produces:

```text
8 × 8 × 8 × 8 × 10 × 10 × 3 = 1,228,800 table entries
```

The central update in [`agents/q_learning.py`](agents/q_learning.py) is:

```text
target = reward + gamma × max Q(next_state, next_action)
Q[state, action] ← Q[state, action]
                    + learning_rate × (target − Q[state, action])
```

During training it uses epsilon-greedy exploration:

- with probability epsilon, choose a random action;
- otherwise, choose the action with the highest Q-value;
- gradually reduce epsilon as interactions increase.

**Advantages**

- Simple and fast.
- Easy to inspect and explain.
- Does not require a neural network.

**Limitations**

- Continuous states must be approximated with bins.
- Different physical states can map to the same table cell; this is state aliasing.
- The table does not smoothly generalize between nearby states.

### 5.2 Deep Q-Network (DQN)

DQN keeps the Q-Learning idea but replaces the table with a neural network.

```text
six observations → MLP → three Q-values
```

The three outputs represent the estimated value of the three torque actions.

The implementation is in [`agents/dqn.py`](agents/dqn.py). It uses two networks:

- **Online network** — trained every time a mini-batch update occurs.
- **Target network** — a delayed copy used to calculate more stable targets.

It also uses the replay buffer in
[`utils/replay_buffer.py`](utils/replay_buffer.py), which stores transitions:

```text
(state, action, reward, next_state, terminated)
```

Instead of learning only from the newest transition, DQN randomly samples old
transitions from the buffer. This reduces the correlation between consecutive
training examples and allows experience to be reused.

The DQN target is:

```text
target = reward + gamma × max Q_target(next_state, next_action)
loss   = Huber(Q_online(state, action), target)
```

**Advantages**

- Works directly with continuous observations.
- Generalizes across similar states through the neural network.
- Reuses experience through replay.

**Limitations**

- Neural-network value learning can be unstable.
- Bootstrapping creates moving targets.
- Performance can vary substantially across random seeds.

The target-network ablation in this project shows that removing the target
network causes severe instability.

### 5.3 Proximal Policy Optimization (PPO)

PPO learns a policy directly:

```text
policy(action | state) = probability of choosing each action
```

The implementation in [`agents/ppo.py`](agents/ppo.py) has:

- an **actor**, which produces probabilities for the three actions;
- a **critic**, which estimates the value of the current state;
- **GAE**, which estimates whether an action was better or worse than expected;
- a **clipped policy objective**, which limits overly large policy changes.

PPO training works as follows:

1. Run the current policy and collect a rollout.
2. Store observations, actions, rewards, old log-probabilities, and values.
3. Calculate advantages using GAE.
4. Compare the updated policy with the old policy.
5. Update the actor and critic for several mini-batch epochs.
6. Discard the rollout and collect fresh data.

The policy ratio is:

```text
ratio = new_action_probability / old_action_probability
```

The clipped objective is conceptually:

```text
policy_loss = -mean(min(
    ratio × advantage,
    clipped_ratio × advantage
))
```

Clipping prevents one batch of data from changing the policy too aggressively.

**Advantages**

- Learns the action policy directly.
- Handles continuous observations naturally.
- Policy clipping makes updates more conservative.

**Limitations**

- It is on-policy: old rollouts are not kept in a replay buffer.
- New data must be collected after each rollout update.
- It has several interacting hyperparameters.

## 6. Main differences at a glance

| Property | Q-Learning | DQN | PPO |
|---|---|---|---|
| Learns | A table of Q-values | A neural Q-function | An actor policy and critic |
| Observation handling | Discretized bins | Continuous input | Continuous input |
| Learning style | Off-policy | Off-policy | On-policy |
| Replay buffer | No | Yes | No |
| Main update | Bellman table update | Neural Bellman loss | Clipped policy-gradient loss |
| Exploration | Epsilon-greedy | Epsilon-greedy | Stochastic action sampling |
| Main stabilizer | Learning rate and epsilon schedule | Replay and target network | GAE and ratio clipping |
| Main weakness | State aliasing | Moving-target instability | Rollout data is discarded |
| Evaluation behavior | Greedy action | Greedy action | Deterministic actor action |

The shortest explanation is:

> Q-Learning learns values in a table. DQN learns values with a neural network. PPO learns the policy that chooses actions.

## 7. Important files to read

Read these in order:

1. [`README.md`](README.md) — project summary, results, and commands.
2. [`config.py`](config.py) — default algorithm hyperparameters.
3. [`agents/q_learning.py`](agents/q_learning.py) — tabular Bellman update.
4. [`agents/dqn.py`](agents/dqn.py) — neural Q-learning update.
5. [`agents/ppo.py`](agents/ppo.py) — actor-critic, GAE, and PPO clipping.
6. [`training/`](training/) — how each agent interacts with Gymnasium.
7. [`experiments/runner.py`](experiments/runner.py) — shared fair-comparison loop.
8. [`configs/study.yaml`](configs/study.yaml) — study budget, seeds, sweeps, and ablations.
9. [`configs/tuned.yaml`](configs/tuned.yaml) — selected hyperparameters.
10. [`analysis/`](analysis/) — statistics, tables, figures, and demonstrations.

### What the other directories do

| Directory/file | Purpose |
|---|---|
| `utils/` | Discretization, replay buffer, seeding, metrics, and plotting helpers |
| `evaluation/` | Common exploration-free evaluation protocol |
| `experiments/` | Tuning, experiment matrices, persistence, and resume-safe run IDs |
| `results/study/` | Raw JSON/CSV records, generated figures, tables, and GIFs |
| `tests/` | Mathematical, component, reproducibility, and integration tests |
| `main.py` | Simpler train/evaluate/compare command-line interface |
| `run_study.py` | Full tuning, matrix, analysis, and demonstration interface |
| `colab/` | Self-contained portable implementation for Google Colab |
| `paper/` | Research paper, references, and primary-source notes |

## 8. How to run it

### Install dependencies

Using `uv`:

```bash
uv sync --locked --extra dev
```

Using `pip`:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Verify the installation

```bash
uv run python scripts/smoke_test.py
uv run pytest -q
```

The test suite currently contains 14 tests covering the mathematical components,
termination handling, reproducibility, and short training runs.

### Run a short demonstration

```bash
uv run python main.py train --algorithm all --budget 5000 --seed 7
```

This uses the simpler training path and is useful for checking that all three
algorithms execute.

### Run the research pipeline

```bash
uv run python run_study.py --workers 4 all
```

The full study includes tuning, the final comparison matrix, sensitivity sweeps,
ablations, figures, tables, and saved demonstrations. It is much more expensive
than the short demonstration. Existing completed runs are skipped automatically.

Run only one stage with:

```bash
uv run python run_study.py --workers 4 tune
uv run python run_study.py --workers 4 matrix
uv run python run_study.py analyse
```

For a quick research-path diagnostic:

```bash
uv run python run_study.py single --method ppo --seed 7 --steps 5000
```

Important: the exact headline results come from `run_study.py` with the YAML
configuration. The simpler `main.py` path is intended for direct experimentation
and uses the Python defaults unless overridden.

## 9. How the comparison stays fair

The project compares algorithms by environment interactions rather than episode
count. Equal episode counts would not be fair because a good policy finishes
episodes earlier and therefore receives fewer environment transitions.

The main study uses:

- 100,000 environment interactions per method and seed;
- five final training seeds: `0` through `4`;
- separate tuning seeds: `100` through `102`;
- evaluation every 5,000 interactions;
- ten fixed held-out evaluation episodes;
- no exploration during evaluation; and
- stored raw results for every evaluation point.

The runner is in [`experiments/runner.py`](experiments/runner.py). The study
configuration is in [`configs/study.yaml`](configs/study.yaml).

## 10. What the stored results show

The final summary is generated from
[`results/study/tables/main_summary.csv`](results/study/tables/main_summary.csv).

| Method | Final return IQM | Final success IQM | Interpretation |
|---|---:|---:|---|
| PPO | `-81.7` | `100%` | Reliable solver within this tested budget |
| DQN | `-434.7` | `24%` | Some seeds learned, but final performance was unstable |
| Q-Learning | `-480.5` | `17%` | Fast baseline, but the discretized representation was insufficient |

Useful visuals:

- [Learning curves](results/study/figures/learning_curves.png) — performance over interactions.
- [Seed stability](results/study/figures/seed_stability.png) — final variation across seeds.
- [Hyperparameter sweeps](results/study/figures/hyperparameter_sweeps.png) — sensitivity to important settings.
- [Ablations](results/study/figures/ablations.png) — effect of removing target networks or PPO clipping.
- [Demonstration GIFs](results/study/demos/) — saved behavior from trained agents.

The results should be described as:

> PPO was more reliable under this environment, search design, implementation, and interaction budget.

Avoid saying:

> PPO is always superior to DQN and Q-Learning.

## 11. A good way to explain the project to someone else

Use this sequence:

1. Show the PPO GIF and explain the swing-up task.
2. Explain the six observations, three actions, reward, and 500-step limit.
3. Show the Q-Learning update and explain why discretization is needed.
4. Show the DQN network, replay buffer, and target network.
5. Show the PPO actor, critic, GAE, and clipped ratio.
6. Explain why `terminated` and `truncated` must be handled differently.
7. Show the learning curve and seed-stability figure.
8. Open the raw CSV or JSON record to show that the figures come from stored data.
9. Finish with the limitations: one environment, five final seeds, finite budget,
   and sensitivity to hyperparameters.

## 12. Questions a friend may ask

**Why does Q-Learning need discretization?**  A table cannot directly index an
uncountably large continuous state space, so the observation is mapped into bins.

**Why does DQN need a target network?**  It makes the bootstrap target change more
slowly, reducing instability from chasing a target produced by the same network
being updated.

**Why does DQN use replay?**  Consecutive environment transitions are correlated.
Random replay samples reduce that correlation and reuse earlier experience.

**Why is PPO on-policy?**  Its probability ratio compares the new policy with the
policy that generated the rollout, so the rollout must come from the current policy.

**What does PPO clip?**  It clips the policy probability ratio, limiting how much
one update can change action probabilities.

**Why are returns negative?**  The environment gives `-1` for each step until
success, so fewer steps produce a less-negative return.

**Does a time-limit truncation mean failure?**  Not necessarily. It means the
external episode limit was reached; the underlying MDP state is not treated as a
true terminal state for bootstrapping.

**Can these results prove PPO is universally best?**  No. They support a
conditional conclusion for this environment, implementation, tuning process,
seed set, and interaction budget.

## 13. Primary references

- [Gymnasium Acrobot documentation](https://gymnasium.farama.org/main/environments/classic_control/acrobot/)
- [Watkins and Dayan — Q-Learning](https://doi.org/10.1007/BF00992698)
- [Mnih et al. — Human-level control through deep reinforcement learning](https://doi.org/10.1038/nature14236)
- [Schulman et al. — Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)
- [Schulman et al. — Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438)
