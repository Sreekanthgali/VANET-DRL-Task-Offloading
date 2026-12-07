import os
import sys
import argparse
import numpy as np
import pandas as pd
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from environment.vanet_env import VANETOffloadingEnv
from agent.dqn_agent import DQNAgent
from baselines.heuristics import LocalOnlyPolicy, RandomPolicy, GreedyPolicy
from utils.metrics import MetricsTracker
from utils.plotting import (
    plot_training_curve,
    plot_density_comparison,
    plot_algorithm_comparison_bar,
    plot_rsu_queue_vs_density,
    plot_action_distribution
)
from sumo.route_generator import generate_routes

def train_dqn(episodes=80, steps_per_episode=50, model_save_path=None):
    """
    Trains the DQN agent using headless SUMO simulation with action masking.
    """
    if model_save_path is None:
        model_save_path = os.path.join(config.MODELS_DIR, "dqn_vanet.pth")

    print(f"\n{'='*60}")
    print(f"Starting DQN Training: {episodes} Episodes, {steps_per_episode} Steps/Ep (Action Masking Enabled)")
    print(f"{'='*60}")

    env = VANETOffloadingEnv(use_gui=False, max_steps=steps_per_episode)
    agent = DQNAgent()
    tracker = MetricsTracker()

    start_time = time.time()

    for ep in range(1, episodes + 1):
        state, _ = env.reset()
        ep_loss = []

        for step in range(steps_per_episode):
            mask = env.get_action_mask()
            action = agent.select_action(state, action_mask=mask, eval_mode=False)
            next_state, reward, terminated, truncated, info = env.step(action)

            done = terminated or truncated
            agent.remember(state, action, reward, next_state, done)
            loss = agent.update()
            if loss > 0:
                ep_loss.append(loss)

            tracker.record_step(
                delay=info.get("delay", 0.0),
                energy=info.get("energy", 0.0),
                success=info.get("success", False),
                action=action,
                reward=reward,
                rsu_queue_delay=info.get("rsu_queue_delay", 0.0)
            )

            state = next_state
            if done:
                break

        agent.decay_epsilon()
        if ep % config.TARGET_UPDATE_FREQ == 0:
            agent.update_target_network()

        summary = tracker.finish_episode(ep)
        avg_loss = np.mean(ep_loss) if ep_loss else 0.0

        if ep % 10 == 0 or ep == 1:
            print(f"Episode {ep:03d}/{episodes:03d} | "
                  f"Reward: {summary['total_reward']:.2f} | "
                  f"Avg Delay: {summary['avg_delay']:.2f}s | "
                  f"Avg Energy: {summary['avg_energy']:.2f}J | "
                  f"Success: {summary['success_rate']:.1f}% | "
                  f"Epsilon: {agent.epsilon:.2f} | "
                  f"Loss: {avg_loss:.4f}")

    env.close()
    elapsed = time.time() - start_time
    print(f"\nTraining completed in {elapsed:.1f}s.")

    # Save agent model
    agent.save(model_save_path)

    # Save metrics and plot convergence
    log_csv = os.path.join(config.LOGS_DIR, "training_metrics.csv")
    tracker.save_csv(log_csv)
    plot_training_curve(log_csv, os.path.join(config.GRAPHS_DIR, "reward_convergence.png"))

    return agent

def evaluate_policies(model_path=None, test_episodes=5, steps_per_ep=50):
    """
    Evaluates Local Execution, Greedy Offloading, and Base DQN across vehicle densities.
    """
    if model_path is None:
        model_path = os.path.join(config.MODELS_DIR, "dqn_vanet.pth")

    print(f"\n{'='*60}")
    print("Starting Comparative Evaluation: Baselines vs Base DQN")
    print(f"{'='*60}")

    agent = DQNAgent()
    if os.path.exists(model_path):
        agent.load(model_path)
    else:
        print("Warning: Model checkpoint not found. Evaluating with untrained agent.")

    policies = {
        "Local Execution": LocalOnlyPolicy(),
        "Greedy Offloading": GreedyPolicy(),
        "Base DQN": agent
    }

    densities = [20, 50, 100]
    routes_file = os.path.join(config.SUMO_DIR, "routes.rou.xml")

    density_results = {algo: [] for algo in policies.keys()}
    dqn_action_dist = {}
    summary_for_bars = {}

    for density in densities:
        print(f"\n--> Simulating Vehicle Density: {density} vehicles")
        # Dynamically generate routes with the target vehicle density
        generate_routes(routes_file, num_vehicles=density)

        for algo_name, policy in policies.items():
            env = VANETOffloadingEnv(use_gui=False, max_steps=steps_per_ep)
            tracker = MetricsTracker()

            for ep in range(1, test_episodes + 1):
                state, _ = env.reset()
                for step in range(steps_per_ep):
                    mask = env.get_action_mask()
                    if algo_name == "Base DQN":
                        action = policy.select_action(state, action_mask=mask, eval_mode=True)
                    elif algo_name == "Greedy Offloading":
                        action = policy.select_action(state, env=env)
                    else:
                        action = policy.select_action(state)

                    next_state, reward, terminated, truncated, info = env.step(action)
                    tracker.record_step(
                        delay=info.get("delay", 0.0),
                        energy=info.get("energy", 0.0),
                        success=info.get("success", False),
                        action=action,
                        reward=reward,
                        rsu_queue_delay=info.get("rsu_queue_delay", 0.0)
                    )
                    state = next_state
                    if terminated or truncated:
                        break
                tracker.finish_episode(ep)

            env.close()

            df_temp = pd.DataFrame(tracker.history)
            avg_delay = float(df_temp["avg_delay"].mean())
            avg_energy = float(df_temp["avg_energy"].mean())
            success_rate = float(df_temp["success_rate"].mean())
            avg_rsu_queue = float(df_temp["avg_rsu_queue"].mean())
            local_pct = float(df_temp["local_pct"].mean())
            v2v_pct = float(df_temp["v2v_pct"].mean())
            rsu_pct = float(df_temp["rsu_pct"].mean())

            density_results[algo_name].append({
                "density": density,
                "avg_delay": avg_delay,
                "avg_energy": avg_energy,
                "success_rate": success_rate,
                "avg_rsu_queue": avg_rsu_queue
            })

            if algo_name == "Base DQN":
                dqn_action_dist[str(density)] = {
                    "local": local_pct,
                    "v2v": v2v_pct,
                    "rsu": rsu_pct
                }

            print(f"   [{algo_name:<17}] Delay: {avg_delay:.2f}s | Energy: {avg_energy:.2f}J | Success: {success_rate:.1f}% | RSU Queue: {avg_rsu_queue:.2f}s")

            # Store highest density metrics for bar comparison chart
            if density == 100:
                summary_for_bars[algo_name] = {
                    "avg_delay": avg_delay,
                    "avg_energy": avg_energy,
                    "success_rate": success_rate
                }

    # Convert to DataFrames
    formatted_density_dfs = {algo: pd.DataFrame(rows) for algo, rows in density_results.items()}

    # Plot all graphs
    print("\nGenerating evaluation graphs in results/graphs/ ...")
    plot_density_comparison(formatted_density_dfs, config.GRAPHS_DIR)
    plot_algorithm_comparison_bar(summary_for_bars, os.path.join(config.GRAPHS_DIR, "algorithm_comparison.png"))
    plot_rsu_queue_vs_density(formatted_density_dfs, os.path.join(config.GRAPHS_DIR, "rsu_queue_vs_density.png"))
    plot_action_distribution(dqn_action_dist, os.path.join(config.GRAPHS_DIR, "action_distribution.png"))
    print("All evaluation plots generated successfully!")

def run_gui_demo(model_path=None, steps=30):
    """
    Runs an interactive visualization demo using sumo-gui.
    """
    if model_path is None:
        model_path = os.path.join(config.MODELS_DIR, "dqn_vanet.pth")

    print(f"\n{'='*60}")
    print("Launching Interactive Demo with SUMO-GUI")
    print(f"{'='*60}")

    agent = DQNAgent()
    if os.path.exists(model_path):
        agent.load(model_path)
    else:
        print("Trained model not found, using Greedy policy for demonstration.")
        agent = None

    env = VANETOffloadingEnv(use_gui=True, max_steps=steps)
    state, _ = env.reset()

    action_names = {0: "LOCAL (Vehicle)", 1: "V2V (Neighbor Vehicle)", 2: "RSU / EDGE"}

    for s in range(1, steps + 1):
        if agent is not None:
            action = agent.select_action(state, action_mask=env.get_action_mask(), eval_mode=True)
        else:
            action = GreedyPolicy().select_action(state, env=env)

        veh_id = env.current_vehicle_id
        task = env.current_task
        task_kb = (task.data_size / (8 * 1024)) if task else 0

        next_state, reward, term, trunc, info = env.step(action)

        print(f"Step {s:03d} | Veh: {veh_id:<7} | Task: {task_kb:5.1f} KB | Action: {action_names[action]:<22} | Delay: {info['delay']:.2f}s | Success: {info['success']}")
        state = next_state
        time.sleep(0.05)
        if term or trunc:
            break

    print(f"\n{'='*60}")
    print("Simulation finished! The SUMO-GUI window is still open.")
    try:
        input("Press [Enter] to close SUMO-GUI... ")
    except Exception:
        pass
    env.close()
    print("SUMO-GUI closed.")

def main():
    parser = argparse.ArgumentParser(description="VANET DRL Task Offloading with SUMO")
    parser.add_argument("--mode", type=str, default="train", choices=["train", "evaluate", "demo", "all"],
                        help="Operation mode: train, evaluate, demo, or all")
    parser.add_argument("--episodes", type=int, default=50, help="Training episodes")
    parser.add_argument("--steps", type=int, default=50, help="Steps per episode")
    args = parser.parse_args()

    if args.mode in ["train", "all"]:
        train_dqn(episodes=args.episodes, steps_per_episode=args.steps)

    if args.mode in ["evaluate", "all"]:
        evaluate_policies()

    if args.mode == "demo":
        run_gui_demo(steps=args.steps)

if __name__ == "__main__":
    main()
