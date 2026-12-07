import os
import pandas as pd
import numpy as np

class MetricsTracker:
    """
    Collects performance statistics during training and evaluation.
    """
    def __init__(self):
        self.reset_episode()
        self.history = []

    def reset_episode(self):
        self.ep_delays = []
        self.ep_energies = []
        self.ep_successes = []
        self.ep_actions = []
        self.ep_rewards = []
        self.ep_rsu_queue_delays = []

    def record_step(self, delay, energy, success, action, reward, rsu_queue_delay=0.0):
        self.ep_delays.append(delay)
        self.ep_energies.append(energy)
        self.ep_successes.append(1 if success else 0)
        self.ep_actions.append(action)
        self.ep_rewards.append(reward)
        self.ep_rsu_queue_delays.append(rsu_queue_delay)

    def finish_episode(self, episode_idx):
        total_tasks = len(self.ep_successes)
        avg_delay = float(np.mean(self.ep_delays)) if total_tasks > 0 else 0.0
        avg_energy = float(np.mean(self.ep_energies)) if total_tasks > 0 else 0.0
        total_energy = float(np.sum(self.ep_energies)) if total_tasks > 0 else 0.0
        success_rate = (float(np.sum(self.ep_successes)) / total_tasks * 100.0) if total_tasks > 0 else 0.0
        total_reward = float(np.sum(self.ep_rewards)) if total_tasks > 0 else 0.0
        avg_rsu_queue = float(np.mean(self.ep_rsu_queue_delays)) if total_tasks > 0 else 0.0

        rsu_ratio = (self.ep_actions.count(2) / total_tasks * 100.0) if total_tasks > 0 else 0.0
        v2v_ratio = (self.ep_actions.count(1) / total_tasks * 100.0) if total_tasks > 0 else 0.0
        local_ratio = (self.ep_actions.count(0) / total_tasks * 100.0) if total_tasks > 0 else 0.0

        summary = {
            "episode": episode_idx,
            "total_reward": total_reward,
            "avg_delay": avg_delay,
            "avg_energy": avg_energy,
            "total_energy": total_energy,
            "success_rate": success_rate,
            "avg_rsu_queue": avg_rsu_queue,
            "local_pct": local_ratio,
            "v2v_pct": v2v_ratio,
            "rsu_pct": rsu_ratio
        }
        self.history.append(summary)
        self.reset_episode()
        return summary

    def save_csv(self, file_path):
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        df = pd.DataFrame(self.history)
        df.to_csv(file_path, index=False)
        print(f"Metrics saved to -> {file_path}")
