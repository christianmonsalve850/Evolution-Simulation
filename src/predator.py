import sys
from pathlib import Path
import math
import bpy
import random 
import numpy as np

from helpers import create_predator
from astar import find_path_a_star
from constants import BIOME_SIZE, STEP_SIZE, X_BOUNDS, Y_BOUNDS, WANDER_TYPE

sys.path.append(str((Path(__file__).resolve().parent.parent.parent.parent / 'src').resolve()))

SEED = 42

random.seed(SEED)
np.random.seed(SEED)

'''Simple Predator class, not as complex as the agent class. Allows for external pressures on
   agents besides food constraints.'''
class Predator:
    def __init__(self, num, controller):
        self.num = num
        self.controller = controller
        self.alive = True
        self.food_limit = 1
        self.obj = create_predator()
        self.vision_radius = (BIOME_SIZE / 4)
        self.speed = 0.3
        self.current_path = []
        self.wander_type = np.random.choice(WANDER_TYPE)
        self.last_damaged_agent = None
    
    def set_spawn(self):
        """
        Randomize the predator's spawn position inside the interior biome bounds.
        """
        half = BIOME_SIZE / 2
        padded_half = half - (BIOME_SIZE / 4)

        x = random.uniform(-padded_half, padded_half)
        y = random.uniform(-padded_half, padded_half)

        self.obj.location.x = x
        self.obj.location.y = y
        self.obj.location.z = 0

    def find_visible_agents(self):
        """
        Find food objects within a circular radius around the agent.
        @param radius (float) search radius to look for food
        @return list of bpy objects: visible food sorted by distance
        """
        px, py, _ = self.obj.location
        radius_sq = self.vision_radius * self.vision_radius

        visible = []

        for agent in self.controller.agents:
            
            ax, ay, _ = agent.obj.location

            # Check if inside circle
            dx = ax - px
            dy = ay - py
            dist_sq = dx*dx + dy*dy

            if dist_sq <= radius_sq:
                visible.append((agent, math.sqrt(dist_sq)))

        visible.sort(key=lambda x: x[1])

        return [item[0] for item in visible]
    
    def find_nearest_agent(self, exclude=None):
        """
        Return the nearest agent to this predator, optionally excluding one agent.
        @param exclude (Agent|None) agent instance to ignore when searching
        @return Agent|None nearest agent or None if none found
        """
        nearest = None
        min_dist = float("inf")

        for agent in self.controller.agents:
            if agent is exclude:
                continue
            if agent.obj is None:
                continue

            dx = agent.obj.location.x - self.obj.location.x
            dy = agent.obj.location.y - self.obj.location.y
            dist = math.hypot(dx, dy)

            if dist < min_dist:
                min_dist = dist
                nearest = agent

        return nearest
    
    def move_towards(self, target, step_size):

        """
        Move the agent towards a target object by up to `step_size`.
        @param target (bpy.types.Object) object to move towards
        @param step_size (float) maximum distance to move this step
        @return bool: True if target reached (or already at target), False otherwise
        """

        if target is None:
            return False

        dx = target.obj.location.x - self.obj.location.x
        dy = target.obj.location.y - self.obj.location.y
        dist = math.hypot(dx, dy)
        
        #1e-6 (like .000001) to avoid division by zero
        if dist < 1e-6:
            return True

        step_size = (step_size + self.speed) * .75

        step = min(step_size, dist)
        self.obj.location.x += (dx / dist) * step
        self.obj.location.y += (dy / dist) * step

        #1e-3 (like .001) to avoid floating point issues
        #Just in case the values are very close
        return dist <= step + 1e-3
    
    def get_movement(self):
        """
        Compute a random (dx, dy) movement vector based on wander type.
        @param step (float) maximum magnitude for dx and dy
        @return tuple(float, float): dx and dy offsets
        """
        step = ((STEP_SIZE +  self.speed) * .75)

        if (self.wander_type == 'up_left'):
            dx = random.uniform(-step, 0)
            dy = random.uniform(0, step)
        elif (self.wander_type == 'up_right'):
            dx = random.uniform(0, step)
            dy = random.uniform(0, step)
        elif (self.wander_type == 'down_left'):
            dx = random.uniform(-step, 0)
            dy = random.uniform(-step, 0)
        else: # down_right
            dx = random.uniform(0, step)
            dy = random.uniform(-step, 0)

        return dx, dy
    
    def attack_agent(self, target, damage=20):
        """
        Damage an agent. If this blow kills it, eat it.
        Predator cannot damage the same agent twice in a row.
        """
        if target is None or target.obj is None:
            return False

        # Do not attack the same agent twice in a row
        if target is self.last_damaged_agent:
            return False

        # Apply damage
        if random.random() < 0.55:
            target.health -= damage
        
        self.last_damaged_agent = target

        # If this blow kills the agent → eat it
        if target.health <= 0:
            target.dead_agent()  # handles removal, rewards, etc.
            self.food_limit -= 1
            return True  # eaten

        return False  # damaged but not eaten
    
    def can_attack(self, target, attack_distance=0.6):
        """
        Check whether `target` agent is within attack distance.
        @param target (Agent) agent to check
        @param attack_distance (float) max distance considered an attack
        @return bool True if within attack distance
        """
        dx = target.obj.location.x - self.obj.location.x
        dy = target.obj.location.y - self.obj.location.y
        return math.hypot(dx, dy) <= attack_distance

    def movement(self):
        """
        Execute the predator's behavior for a simulation tick: chase and attack nearby prey
        (if available) or wander randomly otherwise.
        """
        prey = self.find_nearest_agent(self.last_damaged_agent)

        # --- Case 1: There is prey ---
        if prey is not None and prey.obj is not None and self.food_limit > 0:

            # If close enough, try to attack
            if self.can_attack(prey):
                ate = self.attack_agent(prey, damage=20)
                return  # IMPORTANT: do not move after attacking

            # Otherwise chase prey
            if not self.current_path:
                start = self.obj.location
                end = prey.obj.location
                grid_map = {}
                self.current_path = find_path_a_star(start, end, grid_map)

            self.move_towards(prey, STEP_SIZE)
            return

        # --- Case 2: No prey found → wander ---
        dx, dy = self.get_movement()

        new_x = self.obj.location.x + dx
        new_y = self.obj.location.y + dy

        if new_x < X_BOUNDS[0] or new_x > X_BOUNDS[1]:
            filtered_list = [w for w in WANDER_TYPE if w != self.wander_type]
            self.wander_type = np.random.choice(filtered_list)
            dx *= -1

        if new_y < Y_BOUNDS[0] or new_y > Y_BOUNDS[1]:
            filtered_list = [w for w in WANDER_TYPE if w != self.wander_type]
            self.wander_type = np.random.choice(filtered_list)
            dy *= -1

        self.obj.location.x += dx
        self.obj.location.y += dy