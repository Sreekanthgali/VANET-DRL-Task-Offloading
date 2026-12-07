import os
import sys
import math
import traci

# Ensure config is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

class SumoMobility:
    """
    Interface connecting Python to the SUMO simulation via TraCI.
    """
    def __init__(self, sumocfg_path=None, use_gui=False, step_length=1.0):
        if sumocfg_path is None:
            self.sumocfg_path = os.path.join(config.SUMO_DIR, "simulation.sumocfg")
        else:
            self.sumocfg_path = sumocfg_path
            
        self.use_gui = use_gui
        self.step_length = step_length
        self.is_running = False
        self.current_step = 0

    def start(self):
        """Starts the SUMO process and connects via TraCI."""
        if self.is_running:
            self.close()

        sumo_binary = config.SUMO_GUI_CMD if self.use_gui else config.SUMO_CMD
        sumo_cmd = [
            sumo_binary,
            "-c", self.sumocfg_path,
            "--step-length", str(self.step_length),
            "--start",
            "--no-warnings"
        ]
        if self.use_gui:
            sumo_cmd.extend(["--delay", "150"])
        else:
            sumo_cmd.append("--quit-on-end")
        
        # Start TraCI
        traci.start(sumo_cmd)
        self.is_running = True
        self.current_step = 0
        return True

    def step(self):
        """Advances the simulation by one step."""
        if not self.is_running:
            raise RuntimeError("SUMO simulation is not currently running.")
        
        traci.simulationStep()
        self.current_step += 1

    def get_vehicle_ids(self):
        """Returns list of currently active vehicle IDs on the road."""
        if not self.is_running:
            return []
        return list(traci.vehicle.getIDList())

    def get_vehicle_states(self):
        """
        Extracts positions (x, y), speeds, and lanes for all active vehicles.
        """
        if not self.is_running:
            return {}
        
        states = {}
        for veh_id in self.get_vehicle_ids():
            x, y = traci.vehicle.getPosition(veh_id)
            speed = traci.vehicle.getSpeed(veh_id)
            lane_id = traci.vehicle.getLaneID(veh_id)
            states[veh_id] = {
                "x": x,
                "y": y,
                "speed": speed,
                "lane": lane_id
            }
        return states

    def get_neighbors(self, veh_id, comm_range=config.V2V_COMM_RANGE):
        """
        Finds all active vehicles within comm_range of veh_id.
        Returns list of (neighbor_id, distance).
        """
        if not self.is_running:
            return []
        
        all_states = self.get_vehicle_states()
        if veh_id not in all_states:
            return []

        my_pos = (all_states[veh_id]["x"], all_states[veh_id]["y"])
        neighbors = []

        for other_id, other_data in all_states.items():
            if other_id == veh_id:
                continue
            dist = math.hypot(my_pos[0] - other_data["x"], my_pos[1] - other_data["y"])
            if dist <= comm_range:
                neighbors.append((other_id, dist))
        
        # Sort by closest distance
        neighbors.sort(key=lambda item: item[1])
        return neighbors

    def get_simulation_time(self):
        """Returns current simulation time in seconds."""
        if not self.is_running:
            return 0.0
        return traci.simulation.getTime()

    def close(self):
        """Closes the TraCI connection and shuts down SUMO."""
        if self.is_running:
            try:
                traci.close()
            except Exception:
                pass
            self.is_running = False

if __name__ == "__main__":
    print("Testing SumoMobility bridge...")
    mobility = SumoMobility()
    mobility.start()
    
    for s in range(1, 15):
        mobility.step()
        states = mobility.get_vehicle_states()
        print(f"Step {s}: {len(states)} active vehicles. Active IDs: {list(states.keys())}")
        if states:
            first_veh = list(states.keys())[0]
            print(f"   -> {first_veh}: Pos={states[first_veh]['x']:.1f}, {states[first_veh]['y']:.1f}, Speed={states[first_veh]['speed']:.1f} m/s")
            neighbors = mobility.get_neighbors(first_veh)
            print(f"   -> {first_veh} Neighbors within {config.V2V_COMM_RANGE}m: {neighbors}")
    
    mobility.close()
    print("SumoMobility test completed successfully!")
