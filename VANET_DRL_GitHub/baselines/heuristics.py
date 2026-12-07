import random
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

class LocalOnlyPolicy:
    """Always executes task locally on the vehicle."""
    def __init__(self):
        self.name = "Local Execution"

    def select_action(self, state, env=None):
        return 0

class RandomPolicy:
    """Uniformly selects an offloading action at random."""
    def __init__(self):
        self.name = "Random"

    def select_action(self, state, env=None):
        return random.randint(0, config.ACTION_DIM - 1)

class GreedyPolicy:
    """
    Heuristic policy: calculates the immediate estimated delay for each action
    and chooses the lowest estimated latency.
    """
    def __init__(self):
        self.name = "Greedy Offloading"

    def select_action(self, state, env=None):
        if env is None or env.current_task is None or env.current_veh_data is None:
            return 0

        task = env.current_task
        veh_data = env.current_veh_data
        veh_pos = (veh_data["x"], veh_data["y"])

        # Delay 0: Local
        d_local = task.cpu_cycles / config.VEHICLE_LOCAL_CPU_FREQ

        # Delay 1: V2V
        neighbors = env.mobility.get_neighbors(env.current_vehicle_id)
        if len(neighbors) == 0:
            d_v2v = float("inf")
        else:
            _, dist_neigh = neighbors[0]
            rate_v2v, _, _ = env.channel.calculate_v2v_rate(dist_neigh)
            d_v2v = (task.data_size / max(rate_v2v, 1e3)) + (task.cpu_cycles / config.NEIGHBOR_CPU_FREQ) + 0.01

        # Delay 2: RSU
        rate_v2i, _, _, in_cov = env.channel.calculate_v2i_rate(veh_pos)
        if not in_cov:
            d_rsu = float("inf")
        else:
            queue_delay = env.rsu_queue_cycles / config.RSU_CPU_FREQ
            d_rsu = (task.data_size / max(rate_v2i, 1e3)) + queue_delay + (task.cpu_cycles / config.RSU_CPU_FREQ) + 0.02

        delays = [d_local, d_v2v, d_rsu]
        best_action = delays.index(min(delays))
        return best_action
