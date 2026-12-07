import os
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

def setup_plot_style():
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    plt.rcParams.update({
        'font.size': 12,
        'axes.labelsize': 14,
        'axes.titlesize': 15,
        'xtick.labelsize': 11,
        'ytick.labelsize': 11,
        'legend.fontsize': 11,
        'figure.titlesize': 16,
        'figure.dpi': 300
    })

def plot_training_curve(csv_path, output_path):
    """Plots Episode vs Cumulative Reward convergence."""
    setup_plot_style()
    df = pd.read_csv(csv_path)
    
    fig, ax = plt.subplots(figsize=(8, 5))
    episodes = df["episode"]
    rewards = df["total_reward"]
    
    # Calculate rolling moving average for smooth visualization
    window = max(5, len(df) // 10)
    rolling_reward = rewards.rolling(window=window, min_periods=1).mean()
    
    ax.plot(episodes, rewards, color='#7293CB', alpha=0.35, label='Raw Episode Reward')
    ax.plot(episodes, rolling_reward, color='#D35E60', linewidth=2.5, label=f'Moving Avg (Window={window})')
    
    ax.set_title("DQN Training Convergence in VANET Offloading")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Cumulative Episode Reward")
    ax.legend(loc='lower right')
    ax.grid(True, linestyle='--', alpha=0.6)
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path)
    plt.close()
    print(f"Saved: {output_path}")

def plot_density_comparison(density_results, output_dir):
    """
    Plots Vehicle Density vs Delay, Energy, and Success Rate for all algorithms.
    density_results: dict mapping algo_name -> DataFrame with columns ['density', 'avg_delay', 'avg_energy', 'success_rate']
    """
    setup_plot_style()
    colors = {'Local Execution': '#84BA5B', 'Greedy Offloading': '#E1974C', 'Base DQN': '#D35E60'}
    markers = {'Local Execution': 's', 'Greedy Offloading': 'D', 'Base DQN': 'o'}

    # 1. Density vs Delay
    fig, ax = plt.subplots(figsize=(8, 5))
    for algo, df in density_results.items():
        c = colors.get(algo, '#7293CB')
        m = markers.get(algo, 'o')
        ax.plot(df['density'], df['avg_delay'], marker=m, color=c, linewidth=2, markersize=8, label=algo)
    ax.set_title("Impact of Vehicle Density on Task Delay")
    ax.set_xlabel("Number of Vehicles on Road")
    ax.set_ylabel("Average Latency (s)")
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "latency_vs_density.png"))
    plt.close()

    # 2. Density vs Energy
    fig, ax = plt.subplots(figsize=(8, 5))
    for algo, df in density_results.items():
        c = colors.get(algo, '#7293CB')
        m = markers.get(algo, 'o')
        ax.plot(df['density'], df['avg_energy'], marker=m, color=c, linewidth=2, markersize=8, label=algo)
    ax.set_title("Impact of Vehicle Density on Energy Consumption")
    ax.set_xlabel("Number of Vehicles on Road")
    ax.set_ylabel("Average Energy Consumption (J)")
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "energy_vs_density.png"))
    plt.close()

    # 3. Density vs Success Rate
    fig, ax = plt.subplots(figsize=(8, 5))
    for algo, df in density_results.items():
        c = colors.get(algo, '#7293CB')
        m = markers.get(algo, 'o')
        ax.plot(df['density'], df['success_rate'], marker=m, color=c, linewidth=2, markersize=8, label=algo)
    ax.set_title("Impact of Vehicle Density on Task Success Rate")
    ax.set_xlabel("Number of Vehicles on Road")
    ax.set_ylabel("Task Success Rate (%)")
    ax.set_ylim(0, 105)
    ax.legend(loc='lower left')
    ax.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "success_rate_vs_density.png"))
    plt.close()

def plot_algorithm_comparison_bar(algo_metrics, output_path):
    """
    Plots a multi-panel bar chart comparing all algorithms across Latency, Energy, and Success Rate.
    algo_metrics: dict mapping algo_name -> {'avg_delay': val, 'avg_energy': val, 'success_rate': val}
    """
    setup_plot_style()
    algos = list(algo_metrics.keys())
    delays = [algo_metrics[a]['avg_delay'] for a in algos]
    energies = [algo_metrics[a]['avg_energy'] for a in algos]
    successes = [algo_metrics[a]['success_rate'] for a in algos]

    palette = ['#84BA5B', '#E1974C', '#D35E60']

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.5))

    # Latency Bar
    bars1 = ax1.bar(algos, delays, color=palette[:len(algos)], edgecolor='black', alpha=0.85)
    ax1.set_title("Average Latency")
    ax1.set_ylabel("Latency (s)")
    ax1.grid(True, linestyle='--', alpha=0.5)
    for bar in bars1:
        yval = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2.0, yval + 0.02, f"{yval:.2f}s", ha='center', va='bottom', fontsize=10)

    # Energy Bar
    bars2 = ax2.bar(algos, energies, color=palette[:len(algos)], edgecolor='black', alpha=0.85)
    ax2.set_title("Average Energy")
    ax2.set_ylabel("Energy (J)")
    ax2.grid(True, linestyle='--', alpha=0.5)
    for bar in bars2:
        yval = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2.0, yval + 0.02, f"{yval:.2f}J", ha='center', va='bottom', fontsize=10)

    # Success Rate Bar
    bars3 = ax3.bar(algos, successes, color=palette[:len(algos)], edgecolor='black', alpha=0.85)
    ax3.set_title("Task Success Rate")
    ax3.set_ylabel("Success Rate (%)")
    ax3.set_ylim(0, 115)
    ax3.grid(True, linestyle='--', alpha=0.5)
    for bar in bars3:
        yval = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2.0, yval + 1.5, f"{yval:.1f}%", ha='center', va='bottom', fontsize=10)

    plt.suptitle("Comprehensive Performance Comparison: Baselines vs Base DQN", fontsize=16, y=1.03)
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")

def plot_rsu_queue_vs_density(density_results, output_path):
    """
    Plots Vehicle Density vs RSU Queuing Delay, demonstrating RSU bottleneck mitigation.
    """
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = {'Local Execution': '#84BA5B', 'Greedy Offloading': '#E1974C', 'Base DQN': '#D35E60'}
    markers = {'Local Execution': 's', 'Greedy Offloading': 'D', 'Base DQN': 'o'}

    for algo, df in density_results.items():
        if algo == 'Local Execution':
            continue  # Local does not use RSU
        c = colors.get(algo, '#7293CB')
        m = markers.get(algo, 'o')
        ax.plot(df['density'], df['avg_rsu_queue'], marker=m, color=c, linewidth=2.5, markersize=8, label=algo)

    ax.set_title("RSU Queue Delay vs Vehicle Density (Bottleneck Analysis)")
    ax.set_xlabel("Number of Vehicles on Road")
    ax.set_ylabel("Average RSU Queue Delay (s)")
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")

def plot_action_distribution(dqn_action_dist, output_path):
    """
    Plots the action distribution (Local %, V2V %, RSU %) of Base DQN across vehicle densities.
    dqn_action_dist: dict with keys ['20', '50', '100'] containing {'local': %, 'v2v': %, 'rsu': %}
    """
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(8, 5))

    densities = list(dqn_action_dist.keys())
    x = np.arange(len(densities))
    width = 0.25

    local_pcts = [dqn_action_dist[d]['local'] for d in densities]
    v2v_pcts = [dqn_action_dist[d]['v2v'] for d in densities]
    rsu_pcts = [dqn_action_dist[d]['rsu'] for d in densities]

    rects1 = ax.bar(x - width, local_pcts, width, label='Local Execution', color='#84BA5B', edgecolor='black', alpha=0.85)
    rects2 = ax.bar(x, v2v_pcts, width, label='V2V Offloading', color='#4C72B0', edgecolor='black', alpha=0.85)
    rects3 = ax.bar(x + width, rsu_pcts, width, label='RSU / Edge Offload', color='#C44E52', edgecolor='black', alpha=0.85)

    ax.set_title("Base DQN Offloading Decision Distribution Across Densities")
    ax.set_xlabel("Traffic Density (Vehicles)")
    ax.set_ylabel("Action Selection Percentage (%)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{d} Vehicles" for d in densities])
    ax.set_ylim(0, 100)
    ax.legend(loc='upper right')
    ax.grid(True, linestyle='--', alpha=0.5)

    for rects in [rects1, rects2, rects3]:
        for bar in rects:
            height = bar.get_height()
            if height > 2.0:
                ax.text(bar.get_x() + bar.get_width()/2.0, height + 1.0, f"{height:.1f}%", ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")

