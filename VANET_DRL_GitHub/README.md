# Deep Reinforcement Learning-Based Task Offloading in Vehicular Ad Hoc Networks (VANET)

A complete research-grade simulation framework combining **Eclipse SUMO (Simulation of Urban MObility)** and **Deep Reinforcement Learning (DQN)** in Python for intelligent task offloading in Multi-access Edge Computing (MEC) vehicular environments.

---

## System Architecture

```
                       ┌─────────────────────────┐
                       │       Eclipse SUMO      │
                       │    Microscopic Traffic   │
                       └────────────┬────────────┘
                                    │
                                  TraCI
                                    │
                                    ▼
                       ┌─────────────────────────┐
                       │     SumoMobility        │
                       │  Positions & Velocities │
                       └────────────┬────────────┘
                                    │
                                    ▼
                       ┌─────────────────────────┐
                       │       VANET Model       │
                       │   Wireless V2I & V2V    │
                       └────────────┬────────────┘
                                    │
                                    ▼
                       ┌─────────────────────────┐
                       │  Gymnasium Environment  │
                       │   VANETOffloadingEnv    │
                       └────────────┬────────────┘
                                    │
                   ┌────────────────┼────────────────┐
                   ▼                ▼                ▼
             [0: LOCAL]        [1: V2V]       [2: RSU / EDGE]
```

---

## Project Structure

```
VANET_DRL/
├── sumo/
│   ├── network.nod.xml       # Node definitions (1000m road segment)
│   ├── network.edg.xml       # Edge definitions (2 lanes, 50 km/h)
│   ├── network.net.xml       # Compiled SUMO network
│   ├── routes.rou.xml        # Vehicle trips and routes
│   ├── route_generator.py    # Generates routes for arbitrary vehicle counts
│   └── simulation.sumocfg    # Master SUMO configuration
├── mobility/
│   ├── __init__.py
│   └── sumo_mobility.py      # TraCI interface to query positions, speeds, neighbors
├── environment/
│   ├── __init__.py
│   ├── channel_model.py      # Wireless channel (Shannon rate, path loss, SNR)
│   ├── task_generator.py     # Computational workload generator
│   └── vanet_env.py          # Gymnasium environment (States, Actions, Rewards)
├── agent/
│   ├── __init__.py
│   ├── dqn_agent.py          # PyTorch DQN Agent (Q-network, target network)
│   └── replay_buffer.py      # Experience replay buffer
├── baselines/
│   ├── __init__.py
│   └── heuristics.py         # Local Only, Random, and Greedy policies
├── utils/
│   ├── __init__.py
│   ├── metrics.py            # Performance recorder
│   └── plotting.py           # Publication-ready figure generator
├── models/                   # Saved model weights (dqn_vanet.pth)
├── results/
│   ├── logs/                 # CSV logs
│   └── graphs/               # Generated graphs
├── config.py                 # System and simulation constants
├── main.py                   # Master entrypoint (train, evaluate, demo)
└── requirements.txt
```

---

## How to Run

### 1. Train the DQN Agent (Headless SUMO)
```bash
python main.py --mode train --episodes 50 --steps 50
```
- Trains the agent with experience replay and target network updates.
- Saves model to `models/dqn_vanet.pth`.
- Generates `results/graphs/reward_convergence.png`.

### 2. Run Comparative Evaluation (Baselines vs DQN)
```bash
python main.py --mode evaluate
```
- Evaluates **Local Only**, **Random**, **Greedy**, and **DQN** across 20, 50, and 100 vehicles.
- Generates 4 comparative graphs in `results/graphs/`:
  - `latency_vs_density.png`
  - `energy_vs_density.png`
  - `success_rate_vs_density.png`
  - `algorithm_comparison.png`

### 3. Interactive Graphical Demo (SUMO-GUI)
```bash
python main.py --mode demo
```
- Opens `sumo-gui` window showing moving vehicles.
- Prints live vehicle states, generated tasks, and real-time offloading decisions in the terminal.
