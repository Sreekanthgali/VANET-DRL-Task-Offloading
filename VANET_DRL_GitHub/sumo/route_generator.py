import os
import random

def generate_routes(output_path, num_vehicles=20, sim_time=300, seed=42):
    """
    Generates a SUMO routes file with realistic vehicle departures.
    """
    random.seed(seed)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        f.write('<routes xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/routes_file.xsd">\n')
        
        # Define car vType with standard parameters
        f.write('    <vType id="car" accel="2.6" decel="4.5" sigma="0.5" length="5.0" minGap="2.5" maxSpeed="13.89" guiShape="passenger"/>\n')
        f.write('    <route id="route0" edges="edge0"/>\n\n')
        
        # Spread departures over simulation time
        depart_interval = sim_time / max(num_vehicles, 1)
        for i in range(num_vehicles):
            depart_time = round(i * depart_interval + random.uniform(0.0, max(depart_interval * 0.5, 0.5)), 2)
            f.write(f'    <vehicle id="veh_{i}" type="car" route="route0" depart="{depart_time}" departSpeed="random" departLane="random"/>\n')
            
        f.write('</routes>\n')
    print(f"Generated route file for {num_vehicles} vehicles -> {output_path}")

if __name__ == "__main__":
    import sys
    script_dir = os.path.dirname(os.path.abspath(__file__))
    target = os.path.join(script_dir, "routes.rou.xml")
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    generate_routes(target, num_vehicles=n)
