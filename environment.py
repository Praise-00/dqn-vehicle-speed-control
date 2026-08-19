from __future__ import annotations

import numpy as np


class VehicleEnvironment:
    """
    Reinforcement-learning environment using the exact physical model and
    parameter values from Design Assignment 2.

    Physical states:
        x1 = vehicle speed (m/s)
        x2 = motor current (A)

    Control input:
        u = applied motor voltage (V)

    Original nonlinear model:
        dx1/dt = (Kf/M)x2 - (cv/M)x1 - (cd/M)x1^2
        dx2/dt = -(R/L)x2 - (Ke/L)x1 + (1/L)u

    With the Design Assignment 2 parameter values:
        dx1/dt = 2x2 - 0.5x1 - 0.1x1^2
        dx2/dt = -3x2 - 0.8x1 + u

    DQN state:
        [x1, x2, speed_error, applied_voltage]

    Including the current voltage makes the RL state Markov because the next
    state depends on both the physical states and the present input voltage.

    Actions:
        0 = decrease voltage by 0.05 V
        1 = maintain voltage
        2 = increase voltage by 0.05 V
    """

    ACTION_NAMES = {
        0: "Decrease motor voltage",
        1: "Maintain motor voltage",
        2: "Increase motor voltage",
    }

    def __init__(self, verbose=False):
        self.verbose = verbose

        # --------------------------------------------------------
        # Exact Design Assignment 2 physical parameters
        # --------------------------------------------------------
        self.M = 2.0       # Vehicle mass (kg)
        self.Kf = 4.0      # Force-current coefficient (N/A)
        self.cv = 1.0      # Rolling resistance coefficient (N.s/m)
        self.cd = 0.2      # Nonlinear drag coefficient (N.s^2/m^2)
        self.R = 3.0       # Motor resistance (ohm)
        self.L = 1.0       # Motor inductance (H)
        self.Ke = 0.8      # Back-EMF coefficient (V.s/m)

        # Same sampling interval used in Design Assignment 2
        self.dt = 0.01

        # Ten-second episode
        self.max_steps = 1000

        # Speed-control objective
        self.reference_speed = 1.0

        # Discrete applied-voltage adjustments
        self.minimum_voltage = 0.0
        self.maximum_voltage = 5.0
        self.voltage_step = 0.05

        # Safety limits
        self.maximum_current = 5.0
        self.maximum_speed = 2.0

        # RL dimensions
        self.state_size = 4
        self.action_size = 3

        # Dynamic variables
        self.speed = 0.0
        self.current = 0.0
        self.voltage = 0.0
        self.step_count = 0

    def reset(self, seed=None):
        """Reset the environment and return the initial DQN state."""
        if seed is not None:
            np.random.seed(seed)

        self.speed = float(np.random.uniform(0.0, 0.05))
        self.current = float(np.random.uniform(0.0, 0.02))
        self.voltage = 0.0
        self.step_count = 0

        return self._get_state()

    def step(self, action):
        """
        Apply one DQN action.

        Returns:
            next_state, reward, done, information
        """
        if action not in (0, 1, 2):
            raise ValueError("Action must be 0, 1, or 2.")

        current_state = self._get_state().copy()
        previous_voltage = self.voltage

        # --------------------------------------------------------
        # 1. Apply the selected voltage action
        # --------------------------------------------------------
        if action == 0:
            self.voltage -= self.voltage_step
        elif action == 2:
            self.voltage += self.voltage_step

        self.voltage = float(
            np.clip(
                self.voltage,
                self.minimum_voltage,
                self.maximum_voltage,
            )
        )

        # --------------------------------------------------------
        # 2. Exact Design Assignment 2 state equations
        # --------------------------------------------------------
        dx1_dt = (
            (self.Kf / self.M) * self.current
            - (self.cv / self.M) * self.speed
            - (self.cd / self.M) * self.speed**2
        )

        dx2_dt = (
            -(self.R / self.L) * self.current
            - (self.Ke / self.L) * self.speed
            + (1.0 / self.L) * self.voltage
        )

        # Forward Euler integration
        self.speed += self.dt * dx1_dt
        self.current += self.dt * dx2_dt

        self.speed = max(0.0, float(self.speed))
        self.current = float(self.current)
        self.step_count += 1

        # --------------------------------------------------------
        # 3. Reward
        # --------------------------------------------------------
        speed_error = self.speed - self.reference_speed
        voltage_change = self.voltage - previous_voltage

        # Strong tracking objective and small smoothness penalties
        reward = -(
            5.0 * speed_error**2
            + 0.02 * voltage_change**2
            + 0.001 * self.current**2
        )

        # Encourage accurate regulation near the reference
        if abs(speed_error) <= 0.02:
            reward += 0.25
        elif abs(speed_error) <= 0.05:
            reward += 0.10

        # Discourage overshoot without ending the episode immediately
        if self.speed > self.reference_speed:
            reward -= 2.0 * (self.speed - self.reference_speed)**2

        # --------------------------------------------------------
        # 4. Termination
        # --------------------------------------------------------
        unsafe_current = abs(self.current) >= self.maximum_current
        unsafe_speed = self.speed >= self.maximum_speed
        timeout = self.step_count >= self.max_steps

        done = bool(
            unsafe_current
            or unsafe_speed
            or timeout
        )

        if unsafe_current or unsafe_speed:
            reward -= 25.0

        next_state = self._get_state()

        information = {
            "current_state": current_state,
            "action": action,
            "action_name": self.ACTION_NAMES[action],
            "reward": float(reward),
            "next_state": next_state.copy(),
            "speed": self.speed,
            "current": self.current,
            "voltage": self.voltage,
            "speed_error": speed_error,
            "done": done,
        }

        if self.verbose:
            self._print_transition(information)

        return next_state, float(reward), done, information

    def _get_state(self):
        """
        Return the DQN state:
            [speed, current, speed error, normalized voltage]
        """
        speed_error = self.speed - self.reference_speed
        normalized_voltage = self.voltage / self.maximum_voltage

        return np.array(
            [
                self.speed,
                self.current,
                speed_error,
                normalized_voltage,
            ],
            dtype=np.float32,
        )

    def _print_transition(self, information):
        state = information["current_state"]
        next_state = information["next_state"]

        print("\n" + "=" * 72)
        print("DESIGN ASSIGNMENT 2 VEHICLE: DQN INTERACTION")
        print("=" * 72)
        print(
            "Current state s_t   : "
            f"[x1={state[0]:.4f} m/s, "
            f"x2={state[1]:.4f} A, "
            f"error={state[2]:.4f} m/s, "
            f"u_norm={state[3]:.4f}]"
        )
        print(
            f"Selected action a_t : {information['action']} "
            f"({information['action_name']})"
        )
        print(
            f"Applied voltage u_t : {information['voltage']:.2f} V"
        )
        print(
            f"Reward r_t          : {information['reward']:.6f}"
        )
        print(
            "Next state s_(t+1)  : "
            f"[x1={next_state[0]:.4f} m/s, "
            f"x2={next_state[1]:.4f} A, "
            f"error={next_state[2]:.4f} m/s, "
            f"u_norm={next_state[3]:.4f}]"
        )
        print(
            f"Episode finished    : {information['done']}"
        )
        print("=" * 72)
