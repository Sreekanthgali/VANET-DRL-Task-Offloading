import random
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

class Task:
    def __init__(self, task_id, vehicle_id, data_size, cpu_cycles, deadline):
        self.task_id = task_id
        self.vehicle_id = vehicle_id
        self.data_size = data_size        # bits
        self.cpu_cycles = cpu_cycles      # cycles
        self.deadline = deadline          # seconds
        self.generation_time = 0.0

    def __repr__(self):
        return (f"Task(id={self.task_id}, veh={self.vehicle_id}, "
                f"size={self.data_size/(8*1024):.1f}KB, deadline={self.deadline:.2f}s)")

class TaskGenerator:
    """
    Generates computational tasks for active VANET vehicles.
    """
    def __init__(self, seed=None):
        if seed is not None:
            random.seed(seed)
        self.task_counter = 0

    def generate_task(self, vehicle_id, task_size=None, deadline=None):
        self.task_counter += 1
        if task_size is None:
            size = random.uniform(config.TASK_SIZE_MIN, config.TASK_SIZE_MAX)
        else:
            size = task_size

        cycles = size * config.CYCLES_PER_BIT
        
        if deadline is None:
            dl = random.uniform(config.TASK_DEADLINE_MIN, config.TASK_DEADLINE_MAX)
        else:
            dl = deadline

        return Task(
            task_id=f"T_{self.task_counter}",
            vehicle_id=vehicle_id,
            data_size=size,
            cpu_cycles=cycles,
            deadline=dl
        )
