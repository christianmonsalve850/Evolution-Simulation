import sys
import bpy
import random
import math
import numpy as np
from pathlib import Path
from mathutils import Vector

# sys.path.append('/Users/davey/Downloads/Evolution-Simulation-main/src')
sys.path.append(str((Path(__file__).resolve().parent.parent.parent.parent / 'src').resolve()))

from helpers import get_coords, create_agent
from qlearner import QLearner
import actions
from constants import STEP_SIZE, WANDER_TYPE, REPRODUCTION_PROBABILITY, MAX_SIZE, MAX_SPEED, \
                      MIN_SIZE, MIN_SPEED, MOVE_FACTOR, BASE_ENERGY, ENERGY_FACTOR, FOOD_ENERGY, \
                      ENERGY_SCALING, ACTIONS, MIN_VISION_RADIUS, MAX_VISION_RADIUS
SEED = 42

random.seed(SEED)
np.random.seed(SEED)

class Agent:
    def __init__(self, num, x, y, controller):
        """
        Initialize a new Agent and create its Blender object.
        @param num (int) unique identifier for the agent
        @param x (float) initial x position
        @param y (float) initial y position
        @param energy (int) initial energy amount
        @return None
        """
        self.num = num
        self.controller = controller
        self.alive = True
        self.wander_type = np.random.choice(WANDER_TYPE)
        self.age = 0
        self.gender = np.random.choice(['M', 'F'])
        self.spawn_point = (x, y)
        self.food_eaten = 0
        self.looking_to_mate = False
        self.obj = create_agent(x, y)
        self.size = random.uniform(MIN_SIZE, MAX_SIZE)
        self.speed = random.uniform(MIN_SPEED, MAX_SPEED) * (MAX_SIZE**MOVE_FACTOR / self.size)
        self.energy = BASE_ENERGY + ENERGY_FACTOR * max(0.0,((self.size - MIN_SIZE) - (self.speed - MIN_SPEED))) 
        self.vision_radius = random.uniform(MIN_VISION_RADIUS, MAX_VISION_RADIUS) * ((
            self.size - MIN_SIZE) / (MAX_SIZE - MIN_SIZE))
        self.current_path = []
        self.total_reward = 0
        self.brain = QLearner(
            input_dim=12,    # matches get_state()
            n_actions=len(ACTIONS),  # matches ACTIONS list
            lr=1e-2,
            gamma=0.99
        )
        self.health = 100
        self.num_offspring = 0

        try:
            self.update_color()
            self.obj.scale = (self.size, self.size, self.size)
        except Exception:
            pass

    def normalize_value(self, value, min_val, max_val):
        """
        Normalize a scalar `value` into the range [0.0, 1.0] using the provided bounds.
        @param value (float) value to normalize
        @param min_val (float) lower bound
        @param max_val (float) upper bound
        @return float normalized value in [0.0, 1.0]
        """
        return max(0.0, min(1.0, (
            value - min_val) / (max_val - min_val)))

    def update_color(self):

        #cumulative distribution function 
        speed_norm = self.normalize_value(self.speed,
                                          MIN_SPEED, MAX_SPEED)
        size_norm = self.normalize_value(self.size, 
                                          MIN_SIZE, MAX_SIZE)

        r = .1 + .9 * speed_norm
        b = .1 + .9 * size_norm
        #add green when sense trait is added
        color = (r, 0, b, 1)
        mat_name = f"AgentMat_{self.num}"
        mat = bpy.data.materials.get(mat_name)

        if mat is None:
            mat = bpy.data.materials.new(name=mat_name)
            try:
                mat.use_nodes = False
            except Exception:
                pass
        try:
            mat.diffuse_color = color
        except Exception:
            pass

        if self.obj.data.materials:
            self.obj.data.materials[0] = mat
        else:
            self.obj.data.materials.append(mat)       
    
    def print_agent(self):
        """
        Print a short summary of the agent's id and location to stdout.
        @return None
        """
        print(f"Agent - {self.num}")
        print(f"Gender - {self.gender}")
        print(f"Looking to Mate - {self.looking_to_mate}")
        print("------------\n")
        loc = self.obj.location

    def get_state(self):
        """
        Returns a compact numeric state vector (numpy array).
        Adjust scales / caps to match your simulation ranges.
        """
        # Energy scaled (assume energy reasonably bounded; tune if needed)
        energy_norm = max(0.0, min(1.0, self.energy / 200.0))

        # Food eaten progress to reproduction (normalize by FOOD_LIMIT)
        food_progress = self.food_eaten

        # nearest food distance (cap at vision radius)
        nearest_food = self.find_nearest_food()
        if nearest_food is None:
            dist_food = self.vision_radius  # treat as 'not seen'
            food_in_sight = 0.0
            angle_to_food = 0.0
        else:
            dx = nearest_food.location.x - self.obj.location.x
            dy = nearest_food.location.y - self.obj.location.y
            dist = math.hypot(dx, dy)
            dist_food = min(dist, self.vision_radius)
            food_in_sight = 1.0
            angle_to_food = math.atan2(dy, dx)  # optional: could normalize to [-pi,pi]

        dist_food_norm = dist_food / max(1.0, self.vision_radius)

        looking_to_mate_flag = 1.0 if self.looking_to_mate else 0.0

    # --- Nearest predator ---
        nearest_pred = None
        min_pred_dist = float("inf")
        for pred in self.controller.predators:
            if pred.obj is None:
                continue
            dx = pred.obj.location.x - self.obj.location.x
            dy = pred.obj.location.y - self.obj.location.y
            dist = math.hypot(dx, dy)
            if dist < min_pred_dist:
                min_pred_dist = dist
                nearest_pred = pred

        # Normalize predator distance (capped at vision_radius)
        if nearest_pred is None:
            dist_pred = self.vision_radius
            angle_to_pred = 0.0
            predator_in_sight = 0.0
        else:
            dist_pred = min(min_pred_dist, self.vision_radius)
            angle_to_pred = math.atan2(
                nearest_pred.obj.location.y - self.obj.location.y,
                nearest_pred.obj.location.x - self.obj.location.x,
            )
            predator_in_sight = 1.0

        dist_pred_norm = dist_pred / max(1.0, self.vision_radius)

        health_norm = max(0.0, min(1.0, self.health / 100.0))
        # Build a compact vector. Keep it small!
        state = np.array([
            health_norm,              # NEW
            energy_norm,
            food_progress,
            dist_food_norm,
            food_in_sight,
            looking_to_mate_flag,
            math.cos(angle_to_food),
            math.sin(angle_to_food),
            dist_pred_norm,
            predator_in_sight,
            math.cos(angle_to_pred),
            math.sin(angle_to_pred),
        ], dtype=np.float32)

        return state

    def compute_reward(self, prev_health=None, prev_dist_to_food=None, eaten=False, died=False, reproduced=False, prev_dist_to_pred=None):
        """
        Compute a scalar reward. The function is small and heuristic — tune to taste.
        prev_dist_to_food: previous step distance to food (for shaping)
        eaten: True if the agent just ate this timestep
        died: True if agent died this timestep
        reproduced: True if reproduction occurred
        """
        r = 0.0
        if eaten:
            r += 10.0
        if reproduced:
            r += 30.0
        if died:
            r -= 100.0

        # Penalize losing health (VERY important)
        if prev_health is not None:
            health_delta = self.health - prev_health  # negative if damaged
            r += 0.5 * health_delta   # negative reward if health decreases

        # small step penalty for moving / time
        r -= 0.05

        # reward moving closer to food if we have distance info
        if prev_dist_to_food is not None:
            # get current nearest food distance
            nearest_food = self.find_nearest_food()
            if nearest_food is not None:
                dx = nearest_food.location.x - self.obj.location.x
                dy = nearest_food.location.y - self.obj.location.y
                curr_dist = math.hypot(dx, dy)
                # positive if we decreased distance
                delta = prev_dist_to_food - curr_dist
                r += 0.1 * delta  # scale is small; tune later

            # --- Reward for staying away from predators ---
            # Find nearest predator
            nearest_pred = None
            min_pred_dist = float("inf")
            for pred in self.controller.predators:
                if pred.obj is None:
                    continue
                dx = pred.obj.location.x - self.obj.location.x
                dy = pred.obj.location.y - self.obj.location.y
                dist = math.hypot(dx, dy)
                if dist < min_pred_dist:
                    min_pred_dist = dist
                    nearest_pred = pred

            if nearest_pred is not None:
                if prev_dist_to_pred is not None:
                    # Positive reward if predator is farther than last step
                    delta_pred = min_pred_dist - prev_dist_to_pred
                    r += 0.2 * delta_pred  # scale shaping reward
                else:
                    # optional: small reward for being far from predator initially
                    r += 0.05 * min_pred_dist

        self.total_reward += r
        return r

    def find_visible_food(self):
        """
        Find food objects within a circular radius around the agent.
        @param radius (float) search radius to look for food
        @return list of bpy objects: visible food sorted by distance
        """
        ax, ay, _ = self.obj.location
        radius_sq = self.vision_radius * self.vision_radius

        visible = []

        for food in self.controller.food:
            
            fx, fy, _ = food.location

            # Check if inside circle
            dx = fx - ax
            dy = fy - ay
            dist_sq = dx*dx + dy*dy

            if dist_sq <= radius_sq:
                visible.append((food, math.sqrt(dist_sq)))

        visible.sort(key=lambda x: x[1])

        return [item[0] for item in visible]

    def find_nearest_food(self):
        """
        Return the nearest visible food object or None if none found.
        @return (bpy.types.Object|None) nearest food object or None
        """
        visible_food = self.find_visible_food()

        if len(visible_food) >= 1:
            return visible_food[0]
        
        return None

    def move_towards(self, target, step_size):

        """
        Move the agent towards a target object by up to `step_size`.
        @param target (bpy.types.Object) object to move towards
        @param step_size (float) maximum distance to move this step
        @return bool: True if target reached (or already at target), False otherwise
        """

        if target is None:
            return False

        dx = target.location.x - self.obj.location.x
        dy = target.location.y - self.obj.location.y
        dist = math.hypot(dx, dy)
        
        #1e-6 (like .000001) to avoid division by zero
        if dist < 1e-6:
            return True

        #David's modification
        step_size = (step_size +  self.speed) * .75

        step = min(step_size, dist)
        self.obj.location.x += (dx / dist) * step
        self.obj.location.y += (dy / dist) * step
        #David's modification
        move_factor = 5

        self.energy = max(0.0, self.energy - ((self.size ** 0.75) * (
            self.speed ** 3) * move_factor) * ENERGY_SCALING)

        #1e-3 (like .001) to avoid floating point issues
        #Just in case the values are very close
        return dist <= step + 1e-3

    def try_eat(self, target, eat_distance=0.6):
        """
        Attempt to eat a nearby food object if within `eat_distance`.
        @param target (bpy.types.Object) food object to try to eat
        @param eat_distance (float) maximum distance to consume the food
        @return bool: True if eaten, False otherwise
        """
        if target is None:
            return False
        
        d = math.hypot(
            target.location.x - self.obj.location.x, 
            target.location.y - self.obj.location.y
        )

        if d <= eat_distance:
            try:
                bpy.data.objects.remove(target, do_unlink=True)
            except Exception:
                # best-effort removal; ignore if it fails in non-Blender environment
                pass

            #self.energy += 50
            self.food_eaten += 1
            self.energy = min(self.energy + (FOOD_ENERGY * (1.2 - .4 * self.size)), 100)

            # Remove it from the global food list
            if target in self.controller.food:
                self.controller.food.remove(target)

            return True

        return False
    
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
    
    def dead_agent(self):
        """
        Handle agent death: mark as not alive, place a gravestone object into the scene
        and perform any final visual cleanup.
        """
        grave_path = str((Path(__file__).resolve().parent.parent / 'blender/assets' / 'Gravestone.blend').resolve())
        grave_name = "Grave"
        self.alive = False

        # --- LOAD THE GRAVE OBJECT ---
        with bpy.data.libraries.load(grave_path, link=False) as (data_from, data_to):
            if grave_name in data_from.objects:
                data_to.objects = [grave_name]
            else:
                raise ValueError(f"Object '{grave_name}' not found in {grave_path}")

        grave_obj = data_to.objects[0]
        grave_obj.scale = (0.15, 0.15, 0.15)

        # --- LINK THE OBJECT TO THE SCENE (IMPORTANT!) ---
        bpy.context.scene.collection.objects.link(grave_obj)

        # Tag it so we can delete it later
        grave_obj["is_grave"] = True

        # --- POSITION IT ---
        grave_obj.location = self.obj.location.copy()
        grave_obj.location.z = 0

        # --- CLEAN UP AGENT ---
        self.controller.agents.remove(self)
        try:
            bpy.data.objects.remove(self.obj, do_unlink=True)
        except Exception:
            pass

    def movement(self):
        eaten = False
        reproduced = False
        died = False

        if self.energy <= 0 and self.alive:
            self.dead_agent()
            return
        
        prev_nearest = None
        nf = self.find_nearest_food()
        if nf is not None:
            dx = nf.location.x - self.obj.location.x
            dy = nf.location.y - self.obj.location.y
            prev_nearest = math.hypot(dx, dy)

        # get state
        state = self.get_state()

        # select action from shared Q-learner
        action_idx = self.brain.select_action(state)
        action = ACTIONS[action_idx]

        if action == "move_towards_food":
            actions.move_towards_food(self)
        elif action == "move_to_random_point":
            actions.move_to_random_point(self)
        elif action == "wander":
            actions.wander(self)
        elif action == "stay":
            actions.stay(self)
        elif action == "reproduce":
            actions.reproduce(self)
        elif action == "run":
            actions.run(self)    

            # after acting, compute new state & reward
        new_state = self.get_state()
        
        r = self.compute_reward(prev_dist_to_food=prev_nearest, eaten=eaten, died=died, reproduced=reproduced)

        done = not self.alive  # episode termination flag for agent-level training
        self.brain.store_transition(state, action_idx, r, new_state, done)

        # learn (online update)
        loss = self.brain.learn()

    def find_potential_mates(self):
        mates = []
        ax, ay, _ = self.obj.location

        filtered_agents = [a for a in self.controller.agents if a != self]
        # Constraint Satisfaction Problem
        for other in filtered_agents:
            if other is self:
                continue
            if other.gender == self.gender:
                continue
            if not other.looking_to_mate or not self.looking_to_mate:
                continue

            dx = other.obj.location.x - ax
            dy = other.obj.location.y - ay

            dist = math.hypot(dx, dy)

            if dist <= self.vision_radius:
                mates.append(other)
        return mates
    
    def set_reproduction_status(self):
        
        self.looking_to_mate = random.random() < REPRODUCTION_PROBABILITY

    def mutate_parent_traits(self, mate, mutation_rate=0.05, min_val=0.1, max_val=2.0):
        factor = 1 + random.uniform(-mutation_rate, mutation_rate)
        offSpringSpeed = min(max(((self.speed + mate.speed) / 2) * factor, min_val), max_val)
        offSpringSize = min(max(((self.size + mate.size) / 2) * factor, min_val), max_val)
        offSpringVision = min(max(((self.vision_radius + mate.vision_radius) / 2) * factor, 1.0),10.0)
        return offSpringSpeed, offSpringSize, offSpringVision

    def attempt_reproduction(self):
        """
        Attempt to reproduce with a nearby compatible mate.
        Agents must be of opposite genders, and have sufficient food.
        If both agents want to reproduce, reproduction cost increases.
        """        
        potential_mates = self.find_potential_mates()

        if len(potential_mates) == 0:
            return None
        
        for mate in potential_mates:

            # Deduct energy
            self.energy -= (self.energy * 0.4)
            mate.energy -= (mate.energy * 0.4)

            # Create offspring (position somewhere between parents)
            ox = (self.obj.location.x + mate.obj.location.x) / 2
            oy = (self.obj.location.y + mate.obj.location.y) / 2

            offspring = Agent(num=len(self.controller.agents), x=ox, y=oy, controller=self.controller)
            offspring_speed, offspring_size, offspring_vision = self.mutate_parent_traits(mate)

            offspring.speed = offspring_speed
            offspring.size = offspring_size
            offspring.vision_radius = offspring_vision
            offspring.spawn_point = get_coords()

            parent_brain = np.random.choice([self, mate]).brain
            offspring.brain = parent_brain.clone()
            offspring.brain.mutate_weights()

            self.looking_to_mate = False
            mate.looking_to_mate = False

            self.num_offspring += 1
            mate.num_offspring += 1

            self.controller.agents.append(offspring)
            
            return offspring  # only reproduce once per timestep

        return None