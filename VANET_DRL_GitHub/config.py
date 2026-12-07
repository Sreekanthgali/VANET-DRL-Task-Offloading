import os
import sys

# ---------------------------------------------------------
# SUMO Environment Configuration
# ---------------------------------------------------------
DEFAULT_SUMO_HOME = r"C:\Program Files (x86)\Eclipse\Sumo"
if "SUMO_HOME" not in os.environ and os.path.exists(DEFAULT_SUMO_HOME):
    os.environ["SUMO_HOME"] = DEFAULT_SUMO_HOME

SUMO_HOME = os.environ.get("SUMO_HOME", DEFAULT_SUMO_HOME)
SUMO_BIN_DIR = os.path.join(SUMO_HOME, "bin")

if os.path.exists(SUMO_BIN_DIR) and SUMO_BIN_DIR not in os.environ.get("PATH", ""):
    os.environ["PATH"] = SUMO_BIN_DIR + os.pathsep + os.environ.get("PATH", "")

SUMO_CMD = os.path.join(SUMO_BIN_DIR, "sumo.exe")
SUMO_GUI_CMD = os.path.join(SUMO_BIN_DIR, "sumo-gui.exe")
NETCONVERT_CMD = os.path.join(SUMO_BIN_DIR, "netconvert.exe")

# Base directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SUMO_DIR = os.path.join(BASE_DIR, "sumo")
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
GRAPHS_DIR = os.path.join(RESULTS_DIR, "graphs")
LOGS_DIR = os.path.join(RESULTS_DIR, "logs")

for d in [SUMO_DIR, MODELS_DIR, RESULTS_DIR, GRAPHS_DIR, LOGS_DIR]:
    os.makedirs(d, exist_ok=True)

# ---------------------------------------------------------
# Road Network & VANET Parameters
# ---------------------------------------------------------
ROAD_LENGTH = 1000.0          # meters
ROAD_LANES = 2
VEHICLE_SPEED_LIMIT = 13.89   # m/s (~50 km/h)

# RSU / Edge Server Setup
RSU_POSITION = (500.0, 50.0)  # (x, y) coordinates
RSU_COVERAGE_RADIUS = 250.0   # meters
RSU_CPU_FREQ = 10.0e9         # 10 GHz

# V2V Communication Setup
V2V_COMM_RANGE = 200.0        # meters

# Vehicle Compute Setup
VEHICLE_LOCAL_CPU_FREQ = 2.0e9  # 2 GHz
NEIGHBOR_CPU_FREQ = 1.5e9       # 1.5 GHz
CHIP_CAPACITANCE = 1e-28        # kappa coefficient for energy (P = kappa * f^3)

# ---------------------------------------------------------
# Wireless Channel Parameters
# ---------------------------------------------------------
CARRIER_FREQ = 2.4e9            # 2.4 GHz
BANDWIDTH_V2I = 10e6            # 10 MHz
BANDWIDTH_V2V = 10e6            # 10 MHz
NOISE_POWER_DENSITY = 1e-17     # W/Hz (-174 dBm/Hz approx)
NOISE_POWER_V2I = NOISE_POWER_DENSITY * BANDWIDTH_V2I
NOISE_POWER_V2V = NOISE_POWER_DENSITY * BANDWIDTH_V2V

TX_POWER_VEHICLE = 0.2          # 200 mW (23 dBm)
PATH_LOSS_EXPONENT = 3.0        # Path loss exponent
REFERENCE_DISTANCE = 1.0        # 1 meter

# ---------------------------------------------------------
# Task Generation Parameters
# ---------------------------------------------------------
TASK_SIZE_MIN = 200 * 1024 * 8   # 200 KB in bits
TASK_SIZE_MAX = 1000 * 1024 * 8  # 1000 KB in bits
CYCLES_PER_BIT = 1000            # CPU cycles required per bit
TASK_DEADLINE_MIN = 1.0          # seconds
TASK_DEADLINE_MAX = 3.0          # seconds

# ---------------------------------------------------------
# DRL & Gymnasium Environment Parameters
# ---------------------------------------------------------
STATE_DIM = 12
ACTION_DIM = 3                   # 0: Local, 1: V2V, 2: RSU/Edge

# Reward Weights (Latency & Deadline prioritized)
WEIGHT_DELAY = 0.7
WEIGHT_ENERGY = 0.3
SUCCESS_BONUS = 2.0
DEADLINE_PENALTY = 4.0
OUT_OF_RANGE_PENALTY = 5.0

# DQN Hyperparameters
GAMMA = 0.95
LR = 1e-3
BATCH_SIZE = 64
REPLAY_BUFFER_CAPACITY = 10000
TARGET_UPDATE_FREQ = 10          # episodes
EPSILON_START = 1.0
EPSILON_END = 0.05
EPSILON_DECAY = 0.99
