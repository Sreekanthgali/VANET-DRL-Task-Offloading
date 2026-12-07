import os
import sys
import math
import numpy as np
import gymnasium as gym
from gymnasium import spaces

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from mobility.sumo_mobility import SumoMobility
from environment.channel_model import WirelessChannel
from environment.task_generator import TaskGenerator

class VANETOffloadingEnv(gym.Env):
    """
    Gymnasium Environment for Task Offloading in VANET with SUMO.
    """
    metadata = {"render_modes": ["human"]}

    def __init__(self, sumocfg_path=None, use_gui=False, max_steps=100, num_vehicles=20):
        super().__init__()
        
        self.max_steps = max_steps
        self.num_vehicles = num_vehicles
        self.mobility = SumoMobility(sumocfg_path=sumocfg_path, use_gui=use_gui)
        self.channel = WirelessChannel()
        self.task_gen = TaskGenerator()

        # Action space: 0: Local, 1: V2V, 2: RSU/Edge
        self.action_space = spaces.Discrete(config.ACTION_DIM)

        # Observation space: 12 continuous values
        # [x, y, speed, dist_rsu, num_neighbors, snr_db, task_size, cpu_cycles, deadline, local_cpu, edge_cpu, rsu_queue]
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(config.STATE_DIM,), dtype=np.float32
        )

        self.step_count = 0
        self.rsu_queue_cycles = 0.0  # CPU cycles waiting in RSU queue
        self.current_vehicle_id = None
        self.current_task = None
        self.current_veh_data = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.step_count = 0
        self.rsu_queue_cycles = 0.0

        # Restart SUMO simulation
        self.mobility.start()

        # Step until at least one vehicle appears
        for _ in range(50):
            self.mobility.step()
            veh_states = self.mobility.get_vehicle_states()
            if len(veh_states) > 0:
                break

        state = self._get_next_state()
        return state, {}

    def _get_next_state(self):
        """Finds an active vehicle, creates a task, and builds the normalized state vector."""
        veh_states = self.mobility.get_vehicle_states()
        if not veh_states:
            # If no vehicle is active, step once more
            self.mobility.step()
            veh_states = self.mobility.get_vehicle_states()

        if not veh_states:
            # Fallback default state
            return np.zeros(config.STATE_DIM, dtype=np.float32)

        # Pick one vehicle currently on the road
        veh_ids = list(veh_states.keys())
        self.current_vehicle_id = veh_ids[self.step_count % len(veh_ids)]
        self.current_veh_data = veh_states[self.current_vehicle_id]

        # Generate a computational task for this vehicle
        self.current_task = self.task_gen.generate_task(self.current_vehicle_id)

        # Calculate environment features
        x = self.current_veh_data["x"]
        y = self.current_veh_data["y"]
        speed = self.current_veh_data["speed"]

        # Channel & RSU metrics
        _, snr_v2i, dist_rsu, _ = self.channel.calculate_v2i_rate((x, y))
        neighbors = self.mobility.get_neighbors(self.current_vehicle_id)
        snr_db = 10.0 * math.log10(max(snr_v2i, 1e-6))

        # Normalize features into [0, 1]
        norm_x = np.clip(x / config.ROAD_LENGTH, 0.0, 1.0)
        norm_y = np.clip((y + 50.0) / 150.0, 0.0, 1.0)
        norm_speed = np.clip(speed / 25.0, 0.0, 1.0)
        norm_dist_rsu = np.clip(dist_rsu / config.ROAD_LENGTH, 0.0, 1.0)
        norm_neighbors = np.clip(len(neighbors) / 10.0, 0.0, 1.0)
        norm_snr = np.clip((snr_db + 10.0) / 40.0, 0.0, 1.0)
        norm_task_size = np.clip(self.current_task.data_size / config.TASK_SIZE_MAX, 0.0, 1.0)
        norm_cycles = np.clip(self.current_task.cpu_cycles / (config.TASK_SIZE_MAX * config.CYCLES_PER_BIT), 0.0, 1.0)
        norm_deadline = np.clip(self.current_task.deadline / config.TASK_DEADLINE_MAX, 0.0, 1.0)
        norm_local_cpu = np.clip(config.VEHICLE_LOCAL_CPU_FREQ / 10e9, 0.0, 1.0)
        norm_edge_cpu = np.clip(config.RSU_CPU_FREQ / 15e9, 0.0, 1.0)
        norm_queue = np.clip(self.rsu_queue_cycles / (5.0 * config.RSU_CPU_FREQ), 0.0, 1.0)

        state = np.array([
            norm_x, norm_y, norm_speed, norm_dist_rsu, norm_neighbors, norm_snr,
            norm_task_size, norm_cycles, norm_deadline, norm_local_cpu, norm_edge_cpu, norm_queue
        ], dtype=np.float32)

        return state

    def get_action_mask(self):
        """
        Returns boolean mask [mask_local, mask_v2v, mask_rsu]:
        - Local (0): Always True (1)
        - V2V (1): True if at least one neighbor within 200m exists
        - RSU (2): True if vehicle is within RSU coverage (250m)
        """
        if self.current_veh_data is None:
            return np.array([True, False, False], dtype=bool)

        neighbors = self.mobility.get_neighbors(self.current_vehicle_id)
        has_neighbor = len(neighbors) > 0

        veh_pos = (self.current_veh_data["x"], self.current_veh_data["y"])
        _, _, _, in_cov = self.channel.calculate_v2i_rate(veh_pos)

        return np.array([True, has_neighbor, in_cov], dtype=bool)

    def step(self, action):
        self.step_count += 1
        
        if self.current_task is None or self.current_veh_data is None:
            state = self._get_next_state()
            return state, 0.0, False, False, {}

        task = self.current_task
        veh_data = self.current_veh_data
        veh_pos = (veh_data["x"], veh_data["y"])
        
        delay = 0.0
        energy = 0.0
        penalty = 0.0

        # Action 0: Local computation
        if action == 0:
            delay = task.cpu_cycles / config.VEHICLE_LOCAL_CPU_FREQ
            # Energy: E = kappa * f^2 * cycles
            energy = config.CHIP_CAPACITANCE * (config.VEHICLE_LOCAL_CPU_FREQ ** 2) * task.cpu_cycles

        # Action 1: V2V offloading to closest neighbor
        elif action == 1:
            neighbors = self.mobility.get_neighbors(self.current_vehicle_id)
            if len(neighbors) == 0:
                # Fallback to local if no neighbor available
                delay = (task.cpu_cycles / config.VEHICLE_LOCAL_CPU_FREQ)
                energy = config.CHIP_CAPACITANCE * (config.VEHICLE_LOCAL_CPU_FREQ ** 2) * task.cpu_cycles
                penalty += config.OUT_OF_RANGE_PENALTY
            else:
                closest_neigh_id, dist_neigh = neighbors[0]
                rate_v2v, _, _ = self.channel.calculate_v2v_rate(dist_neigh)
                tx_delay = task.data_size / max(rate_v2v, 1e3)
                tx_energy = config.TX_POWER_VEHICLE * tx_delay
                comp_delay = task.cpu_cycles / config.NEIGHBOR_CPU_FREQ
                delay = tx_delay + comp_delay + 0.01  # 10ms ack/return delay
                energy = tx_energy

        # Action 2: RSU / Edge offloading
        elif action == 2:
            rate_v2i, _, dist_rsu, in_cov = self.channel.calculate_v2i_rate(veh_pos)
            if not in_cov:
                # Fallback to local with penalty if out of coverage
                delay = (task.cpu_cycles / config.VEHICLE_LOCAL_CPU_FREQ)
                energy = config.CHIP_CAPACITANCE * (config.VEHICLE_LOCAL_CPU_FREQ ** 2) * task.cpu_cycles
                penalty += config.OUT_OF_RANGE_PENALTY
            else:
                tx_delay = task.data_size / max(rate_v2i, 1e3)
                tx_energy = config.TX_POWER_VEHICLE * tx_delay
                queue_delay = self.rsu_queue_cycles / config.RSU_CPU_FREQ
                comp_delay = task.cpu_cycles / config.RSU_CPU_FREQ
                delay = tx_delay + queue_delay + comp_delay + 0.02  # 20ms return delay
                energy = tx_energy
                # Enqueue cycles into RSU
                self.rsu_queue_cycles += task.cpu_cycles

        # Check deadline adherence & compute reward
        if delay <= task.deadline:
            success = True
            time_saved = max(0.0, (task.deadline - delay) / task.deadline)
            reward = config.SUCCESS_BONUS * (1.0 + time_saved) - (
                config.WEIGHT_DELAY * (delay / task.deadline) +
                config.WEIGHT_ENERGY * (energy / 0.5)
            ) - penalty
        else:
            success = False
            overdue = (delay - task.deadline) / task.deadline
            reward = - config.DEADLINE_PENALTY - overdue - (
                config.WEIGHT_DELAY * (delay / 2.0) +
                config.WEIGHT_ENERGY * (energy / 0.5)
            ) - penalty

        # Advance SUMO simulation
        self.mobility.step()
        # Edge server processes queued cycles during 1 simulation second
        current_rsu_queue_delay = self.rsu_queue_cycles / config.RSU_CPU_FREQ
        self.rsu_queue_cycles = max(0.0, self.rsu_queue_cycles - config.RSU_CPU_FREQ * 1.0)

        # Check termination
        terminated = self.step_count >= self.max_steps
        truncated = False

        next_state = self._get_next_state()
        info = {
            "delay": delay,
            "energy": energy,
            "success": success,
            "action": action,
            "task_size_kb": task.data_size / (8 * 1024),
            "deadline": task.deadline,
            "rsu_queue_delay": current_rsu_queue_delay
        }

        return next_state, reward, terminated, truncated, info

        return next_state, reward, terminated, truncated, info

    def render(self):
        pass

    def close(self):
        self.mobility.close()
