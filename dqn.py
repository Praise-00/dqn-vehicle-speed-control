from __future__ import annotations

from collections import deque, namedtuple
from pathlib import Path
import csv
import random
import subprocess
import sys

import numpy as np
import torch
from torch import nn

from environment import VehicleEnvironment


# ============================================================
# 1. DQN SETTINGS
# ============================================================

SEED = 42
EPISODES = 400

BATCH_SIZE = 128
MEMORY_SIZE = 50_000
MIN_MEMORY = 2_000

LEARNING_RATE = 0.0003
GAMMA = 0.99

EPSILON_START = 1.0
EPSILON_MIN = 0.02
EPSILON_DECAY = 0.99

# Soft target-network update coefficient
TAU = 0.005

MODEL_NAME = "design2_improved_dqn.pth"
RESULTS_FOLDER = Path("results")

PRINT_EVALUATION_TRANSITIONS = False


# ============================================================
# 2. RANDOM SEED
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)


# ============================================================
# 3. EXPERIENCE REPLAY MEMORY
# ============================================================

Experience = namedtuple(
    "Experience",
    [
        "state",
        "action",
        "reward",
        "next_state",
        "done",
    ],
)


class ReplayMemory:
    def __init__(self, capacity):
        self.memory = deque(maxlen=capacity)

    def add(
        self,
        state,
        action,
        reward,
        next_state,
        done,
    ):
        self.memory.append(
            Experience(
                state,
                action,
                reward,
                next_state,
                done,
            )
        )

    def sample(
        self,
        batch_size,
        device,
    ):
        mini_batch = random.sample(
            self.memory,
            batch_size,
        )

        states = torch.as_tensor(
            np.asarray(
                [item.state for item in mini_batch]
            ),
            dtype=torch.float32,
            device=device,
        )

        actions = torch.as_tensor(
            [item.action for item in mini_batch],
            dtype=torch.long,
            device=device,
        ).unsqueeze(1)

        rewards = torch.as_tensor(
            [item.reward for item in mini_batch],
            dtype=torch.float32,
            device=device,
        ).unsqueeze(1)

        next_states = torch.as_tensor(
            np.asarray(
                [item.next_state for item in mini_batch]
            ),
            dtype=torch.float32,
            device=device,
        )

        dones = torch.as_tensor(
            [item.done for item in mini_batch],
            dtype=torch.float32,
            device=device,
        ).unsqueeze(1)

        return (
            states,
            actions,
            rewards,
            next_states,
            dones,
        )

    def __len__(self):
        return len(self.memory)


# ============================================================
# 4. DEEP Q-NETWORK
# ============================================================

class DQN(nn.Module):
    """
    Fully connected Deep Q-Network.

    Architecture (Design Assignment 3, Step 2):
        Input (state_size)
            -> Linear(64) -> ReLU
            -> Linear(64) -> ReLU
            -> Output (action_size)

    The network maps the vehicle state to one estimated Q-value
    (expected cumulative reward) for each discrete voltage action:
        0 = decrease voltage, 1 = maintain voltage, 2 = increase voltage.
    """

    def __init__(self, state_size, action_size, hidden_size=64):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(state_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, action_size),
        )

        # Kaiming initialization suits ReLU activations and keeps
        # early-training Q-values well scaled.
        for layer in self.network:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_uniform_(layer.weight, nonlinearity="relu")
                nn.init.zeros_(layer.bias)

    def forward(self, state):
        """Return Q-values for every action given the input state."""
        return self.network(state)


# ============================================================
# 5. EPSILON-GREEDY ACTION SELECTION
# ============================================================

def select_action(
    state,
    policy_network,
    epsilon,
    action_size,
    device,
):
    if random.random() < epsilon:
        return random.randrange(action_size)

    state_tensor = torch.as_tensor(
        state,
        dtype=torch.float32,
        device=device,
    ).unsqueeze(0)

    with torch.no_grad():
        q_values = policy_network(
            state_tensor
        )

    return int(
        torch.argmax(
            q_values,
            dim=1,
        ).item()
    )


# ============================================================
# 6. DOUBLE-DQN BELLMAN TARGET
# ============================================================

def calculate_q_values_and_target(
    policy_network,
    target_network,
    states,
    actions,
    rewards,
    next_states,
    dones,
):
    # Current Q_policy(s_t, a_t)
    current_q_values = policy_network(
        states
    ).gather(
        1,
        actions,
    )

    with torch.no_grad():
        # Double DQN:
        # policy network selects the next action
        next_actions = policy_network(
            next_states
        ).argmax(
            dim=1,
            keepdim=True,
        )

        # target network evaluates that selected action
        next_q_values = target_network(
            next_states
        ).gather(
            1,
            next_actions,
        )

        bellman_targets = (
            rewards
            + GAMMA
            * next_q_values
            * (1.0 - dones)
        )

    return (
        current_q_values,
        bellman_targets,
    )


# ============================================================
# 7. POLICY-NETWORK UPDATE
# ============================================================

def update_policy_network(
    policy_network,
    target_network,
    optimizer,
    memory,
    device,
):
    (
        states,
        actions,
        rewards,
        next_states,
        dones,
    ) = memory.sample(
        BATCH_SIZE,
        device,
    )

    (
        current_q_values,
        bellman_targets,
    ) = calculate_q_values_and_target(
        policy_network,
        target_network,
        states,
        actions,
        rewards,
        next_states,
        dones,
    )

    loss = nn.SmoothL1Loss()(
        current_q_values,
        bellman_targets,
    )

    optimizer.zero_grad()
    loss.backward()

    torch.nn.utils.clip_grad_norm_(
        policy_network.parameters(),
        max_norm=1.0,
    )

    optimizer.step()

    return float(loss.item())


# ============================================================
# 8. SOFT TARGET-NETWORK UPDATE
# ============================================================

def soft_update_target_network(
    policy_network,
    target_network,
):
    with torch.no_grad():
        for target_parameter, policy_parameter in zip(
            target_network.parameters(),
            policy_network.parameters(),
        ):
            target_parameter.data.mul_(
                1.0 - TAU
            )

            target_parameter.data.add_(
                TAU * policy_parameter.data
            )


# ============================================================
# 9. CSV SAVING
# ============================================================

def save_csv(
    file_path,
    columns,
):
    file_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    column_names = list(
        columns.keys()
    )

    rows = zip(
        *[
            columns[name]
            for name in column_names
        ]
    )

    with file_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.writer(file)
        writer.writerow(column_names)
        writer.writerows(rows)


# ============================================================
# 10. TRAINING
# ============================================================

def train():
    set_seed(SEED)

    device = torch.device("cpu")
    print("Device:", device)

    environment = VehicleEnvironment(
        verbose=False
    )

    policy_network = DQN(
        environment.state_size,
        environment.action_size,
    ).to(device)

    target_network = DQN(
        environment.state_size,
        environment.action_size,
    ).to(device)

    target_network.load_state_dict(
        policy_network.state_dict()
    )

    target_network.eval()

    optimizer = torch.optim.AdamW(
        policy_network.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-5,
    )

    memory = ReplayMemory(
        MEMORY_SIZE
    )

    epsilon = EPSILON_START

    rewards_per_episode = []
    losses_per_episode = []
    epsilon_history = []
    final_errors = []

    best_average_reward = -float("inf")

    for episode in range(
        1,
        EPISODES + 1,
    ):
        state = environment.reset()

        episode_reward = 0.0
        episode_losses = []
        final_error = 0.0

        for _ in range(
            environment.max_steps
        ):
            action = select_action(
                state,
                policy_network,
                epsilon,
                environment.action_size,
                device,
            )

            (
                next_state,
                reward,
                done,
                information,
            ) = environment.step(action)

            memory.add(
                state,
                action,
                reward,
                next_state,
                done,
            )

            state = next_state
            episode_reward += reward
            final_error = information["speed_error"]

            if len(memory) >= MIN_MEMORY:
                loss = update_policy_network(
                    policy_network,
                    target_network,
                    optimizer,
                    memory,
                    device,
                )

                episode_losses.append(
                    loss
                )

                soft_update_target_network(
                    policy_network,
                    target_network,
                )

            if done:
                break

        epsilon = max(
            EPSILON_MIN,
            epsilon * EPSILON_DECAY,
        )

        average_loss = (
            float(
                np.mean(
                    episode_losses
                )
            )
            if episode_losses
            else 0.0
        )

        rewards_per_episode.append(
            episode_reward
        )

        losses_per_episode.append(
            average_loss
        )

        epsilon_history.append(
            epsilon
        )

        final_errors.append(
            final_error
        )

        # Save the best model based on the latest 20-episode reward average.
        if len(rewards_per_episode) >= 20:
            recent_average_reward = float(
                np.mean(
                    rewards_per_episode[-20:]
                )
            )

            if recent_average_reward > best_average_reward:
                best_average_reward = recent_average_reward

                torch.save(
                    policy_network.state_dict(),
                    MODEL_NAME,
                )

        if (
            episode == 1
            or episode % 10 == 0
        ):
            print(
                f"Episode {episode:3d}/{EPISODES} | "
                f"Reward: {episode_reward:9.3f} | "
                f"Loss: {average_loss:8.5f} | "
                f"Epsilon: {epsilon:.3f} | "
                f"Final error: {final_error:+.4f}"
            )

    # Ensure a model exists even if training was interrupted early.
    if not Path(MODEL_NAME).exists():
        torch.save(
            policy_network.state_dict(),
            MODEL_NAME,
        )

    save_csv(
        RESULTS_FOLDER
        / "training_history.csv",
        {
            "episode": list(
                range(
                    1,
                    EPISODES + 1,
                )
            ),
            "reward": rewards_per_episode,
            "loss": losses_per_episode,
            "epsilon": epsilon_history,
            "final_error": final_errors,
        },
    )

    # Load the best stored policy for evaluation.
    policy_network.load_state_dict(
        torch.load(
            MODEL_NAME,
            map_location=device,
            weights_only=True,
        )
    )

    print("\nTraining completed.")
    print(
        "Best model saved as:",
        Path(MODEL_NAME).resolve(),
    )

    return (
        policy_network,
        device,
    )


# ============================================================
# 11. EVALUATION
# ============================================================

def evaluate(
    policy_network,
    device,
):
    environment = VehicleEnvironment(
        verbose=PRINT_EVALUATION_TRANSITIONS
    )

    state = environment.reset(
        seed=SEED
    )

    policy_network.eval()

    times = []
    speeds = []
    currents = []
    voltages = []
    actions = []
    rewards = []
    errors = []

    total_reward = 0.0

    for step in range(
        environment.max_steps
    ):
        state_tensor = torch.as_tensor(
            state,
            dtype=torch.float32,
            device=device,
        ).unsqueeze(0)

        with torch.no_grad():
            action = int(
                torch.argmax(
                    policy_network(
                        state_tensor
                    ),
                    dim=1,
                ).item()
            )

        (
            next_state,
            reward,
            done,
            information,
        ) = environment.step(action)

        times.append(
            step * environment.dt
        )

        speeds.append(
            information["speed"]
        )

        currents.append(
            information["current"]
        )

        voltages.append(
            information["voltage"]
        )

        actions.append(
            action
        )

        rewards.append(
            reward
        )

        errors.append(
            information["speed_error"]
        )

        total_reward += reward
        state = next_state

        if done:
            break

    # Accuracy measures over the final 20% of the evaluation.
    steady_start = max(
        0,
        int(0.8 * len(speeds)),
    )

    steady_speed = np.asarray(
        speeds[steady_start:]
    )

    steady_error = steady_speed - environment.reference_speed

    mean_absolute_error = float(
        np.mean(
            np.abs(
                steady_error
            )
        )
    )

    rmse = float(
        np.sqrt(
            np.mean(
                steady_error**2
            )
        )
    )

    save_csv(
        RESULTS_FOLDER
        / "evaluation_history.csv",
        {
            "time": times,
            "speed": speeds,
            "current": currents,
            "voltage": voltages,
            "action": actions,
            "reward": rewards,
            "error": errors,
        },
    )

    print("\nEvaluation summary")
    print("-----------------------")
    print(
        f"Total reward: "
        f"{total_reward:.3f}"
    )
    print(
        f"Final speed x1: "
        f"{speeds[-1]:.4f} m/s"
    )
    print(
        f"Final current x2: "
        f"{currents[-1]:.4f} A"
    )
    print(
        f"Reference speed: "
        f"{environment.reference_speed:.4f} m/s"
    )
    print(
        f"Final speed error: "
        f"{errors[-1]:+.4f} m/s"
    )
    print(
        f"Final applied voltage: "
        f"{voltages[-1]:.2f} V"
    )
    print(
        f"Steady-state MAE: "
        f"{mean_absolute_error:.4f} m/s"
    )
    print(
        f"Steady-state RMSE: "
        f"{rmse:.4f} m/s"
    )
    print(
        f"Evaluation steps: "
        f"{len(times)}"
    )


# ============================================================
# 12. PLOT GENERATION
# ============================================================

def create_plots_in_separate_process():
    plotting_program = r"""
from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


RESULTS_FOLDER = Path("results")
REFERENCE_SPEED = 1.0


def read_csv(file_path):
    with file_path.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as file:
        reader = csv.DictReader(file)
        rows = list(reader)
        field_names = reader.fieldnames

    data = {}

    for field_name in field_names:
        data[field_name] = [
            float(row[field_name])
            for row in rows
        ]

    return data


def save_plot(
    x,
    y,
    x_label,
    y_label,
    title,
    file_name,
):
    plt.figure(figsize=(8, 5))
    plt.plot(x, y)
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.title(title)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(
        RESULTS_FOLDER / file_name,
        dpi=200,
    )
    plt.close()


training = read_csv(
    RESULTS_FOLDER / "training_history.csv"
)

save_plot(
    training["episode"],
    training["reward"],
    "Episode",
    "Cumulative Reward",
    "Cumulative Reward versus Episode",
    "reward_vs_episode.png",
)

save_plot(
    training["episode"],
    training["loss"],
    "Episode",
    "Average Huber Loss",
    "Training Loss versus Episode",
    "loss_vs_episode.png",
)

save_plot(
    training["episode"],
    training["epsilon"],
    "Episode",
    "Exploration Rate",
    "Exploration Rate versus Episode",
    "epsilon_vs_episode.png",
)

save_plot(
    training["episode"],
    training["final_error"],
    "Episode",
    "Final Speed Error (m/s)",
    "Final Speed Error versus Episode",
    "final_error_vs_episode.png",
)


evaluation = read_csv(
    RESULTS_FOLDER / "evaluation_history.csv"
)

plt.figure(figsize=(8, 5))
plt.plot(
    evaluation["time"],
    evaluation["speed"],
    label="Vehicle speed x1",
)
plt.axhline(
    REFERENCE_SPEED,
    linestyle="--",
    label="Reference speed",
)
plt.xlabel("Time (s)")
plt.ylabel("Vehicle Speed x1 (m/s)")
plt.title("Vehicle Speed versus Time")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(
    RESULTS_FOLDER / "speed_vs_time.png",
    dpi=200,
)
plt.close()


save_plot(
    evaluation["time"],
    evaluation["current"],
    "Time (s)",
    "Motor Current x2 (A)",
    "Motor Current versus Time",
    "current_vs_time.png",
)

save_plot(
    evaluation["time"],
    evaluation["voltage"],
    "Time (s)",
    "Applied Voltage u (V)",
    "Applied Motor Voltage versus Time",
    "voltage_vs_time.png",
)

save_plot(
    evaluation["time"],
    evaluation["action"],
    "Time (s)",
    "Action ID",
    "Selected Action versus Time",
    "action_vs_time.png",
)

save_plot(
    evaluation["time"],
    evaluation["error"],
    "Time (s)",
    "Speed Error (m/s)",
    "Speed Error versus Time",
    "speed_error_vs_time.png",
)

save_plot(
    evaluation["time"],
    evaluation["reward"],
    "Time (s)",
    "Immediate Reward",
    "Evaluation Reward versus Time",
    "evaluation_reward_vs_time.png",
)

print(
    "Plots saved in:",
    RESULTS_FOLDER.resolve(),
)
"""

    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            plotting_program,
        ],
        capture_output=True,
        text=True,
    )

    if completed.returncode == 0:
        print(
            completed.stdout.strip()
        )
    else:
        print(
            "\nTraining and evaluation completed successfully."
        )
        print(
            "CSV files were saved, but plot generation failed."
        )
        print(
            completed.stderr
        )


# ============================================================
# 13. MAIN PROGRAM
# ============================================================

if __name__ == "__main__":
    (
        trained_policy_network,
        device,
    ) = train()

    evaluate(
        trained_policy_network,
        device,
    )

    del trained_policy_network

    create_plots_in_separate_process()
