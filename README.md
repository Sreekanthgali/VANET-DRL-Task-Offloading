# Deep Reinforcement Learning-Based Task Offloading in Vehicular Ad Hoc Networks (VANET)

## Project Overview

This project presents a Deep Reinforcement Learning (DRL)-based task offloading framework for Vehicular Ad Hoc Networks (VANETs).

It integrates **Eclipse SUMO** for realistic vehicle mobility simulation and **Python with PyTorch** for implementing a Deep Q-Network (DQN) agent.

The framework intelligently determines where computational tasks should be executed:

- **Local Computing:** Processing tasks on the vehicle's onboard unit (OBU).
- **Vehicle-to-Vehicle (V2V):** Offloading tasks to nearby vehicles.
- **Vehicle-to-Infrastructure (V2I):** Offloading tasks to Roadside Units (RSUs).

The objective is to improve task execution performance through intelligent offloading decisions in dynamic vehicular environments.

## Technologies Used

- Python
- PyTorch
- Deep Q-Network (DQN)
- Eclipse SUMO
- TraCI
- Gymnasium
- NumPy
- Matplotlib

## System Architecture

```text
             Eclipse SUMO
          (Traffic Simulation)
                    |
                  TraCI
                    |
                    v
              SumoMobility
          (Vehicle Positions
             and Speeds)
                    |
                    v
               VANET Model
             (V2V and V2I)
                    |
                    v
          Gymnasium Environment
             (VANETOffloadingEnv)
                    |
                    v
              DQN Agent
                    |
          +---------+---------+
          |         |         |
          v         v         v
        LOCAL      V2V      V2I / RSU
          |         |         |
          +---------+---------+
                    |
             Task Execution
```

## Project Structure

```text
VANET_DRL/
│
├── agent/
│   ├── dqn_agent.py
│   └── replay_buffer.py
│
├── baselines/
│   └── heuristics.py
│
├── environment/
│   ├── channel_model.py
│   ├── task_generator.py
│   └── vanet_env.py
│
├── mobility/
│   └── sumo_mobility.py
│
├── models/
│   └── dqn_vanet.pth
│
├── results/
│   ├── logs/
│   └── graphs/
│
├── sumo/
│   ├── network.nod.xml
│   ├── network.edg.xml
│   ├── network.net.xml
│   ├── routes.rou.xml
│   ├── route_generator.py
│   └── simulation.sumocfg
│
├── utils/
│   ├── metrics.py
│   └── plotting.py
│
├── config.py
├── drlo_vanet_runner.py
├── main.py
├── requirements.txt
└── README.md
```

## Implemented Algorithms

The framework supports comparison between the following task offloading strategies:

1. **Local Only:** Executes tasks on the vehicle itself.
2. **Random:** Selects an offloading destination randomly.
3. **Greedy:** Uses a heuristic-based offloading strategy.
4. **DQN:** Uses Deep Q-Learning to learn task offloading decisions.

## How to Run

### 1. Train the DQN Agent

```bash
python main.py --mode train --episodes 50 --steps 50
```

The training process uses experience replay and a target network.

### 2. Comparative Evaluation

```bash
python main.py --mode evaluate
```

Compares Local Only, Random, Greedy, and DQN strategies across different vehicle densities.

### 3. Interactive Simulation

```bash
python main.py --mode demo
```

Runs the simulation using SUMO-GUI and displays vehicle movements and task offloading decisions.

## Expected Outputs

The framework is designed to generate simulation logs, trained model weights, and performance visualizations.

The specified evaluation graphs include:

- Latency vs Vehicle Density
- Energy vs Vehicle Density
- Success Rate vs Vehicle Density
- Algorithm Comparison

## Research Focus

- Intelligent task offloading in VANETs.
- Deep Reinforcement Learning for decision-making.
- Vehicle-to-Vehicle and Vehicle-to-Infrastructure communication.
- Edge computing using Roadside Units.
- Performance evaluation under different vehicle densities.

## Author

**Sreekanth Gali**

B.Tech – Electronics and Communication Engineering

G. Pullaiah College of Engineering and Technology

GitHub: [Sreekanthgali](https://github.com/Sreekanthgali)

---

*This project is developed as part of a final-year engineering research project.*
