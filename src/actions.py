from constants import STEP_SIZE, X_BOUNDS, Y_BOUNDS, WANDER_TYPE, ENERGY_SCALING
import sys
import random
import numpy as np
from pathlib import Path
import math

from astar import find_path_a_star

sys.path.append(str((Path(__file__).resolve().parent.parent.parent.parent / 'src').resolve()))

def move_towards_food(agent):
    """
    Move `agent` toward its nearest food. Uses A* pathfinding when no current path
    is available and attempts to eat when the target is reached.
    @param agent (Agent) agent performing the action
    """
    nf = agent.find_nearest_food()
    if nf is not None:
        if not agent.current_path:
            start = agent.obj.location
            end = nf.location
            grid_map = {}
            agent.current_path = find_path_a_star(start, end, grid_map)
        reached = agent.move_towards(nf, STEP_SIZE)

        if reached:
            eaten = agent.try_eat(nf)

def move_to_random_point(agent):
    """
    Move the `agent` by a small random step within biome bounds and apply energy cost.
    @param agent (Agent) agent to move
    """
    dx = random.uniform(-STEP_SIZE, STEP_SIZE)
    dy = random.uniform(-STEP_SIZE, STEP_SIZE)

    if (agent.obj.location.x + dx < X_BOUNDS[0]) or (agent.obj.location.x + dx > X_BOUNDS[1]):
        dx *= -1
    if (agent.obj.location.y + dy < Y_BOUNDS[0]) or (agent.obj.location.y + dy > Y_BOUNDS[1]):
        dy *= -1

    # create simple object-like with location attributes for move_towards
    agent.obj.location.x += dx
    agent.obj.location.y += dy

    move_factor = 5
    agent.energy = max(0.0, agent.energy - ((agent.size ** 0.75) * (
        agent.speed ** 3) * move_factor) * ENERGY_SCALING)

def wander(agent):
    """
    Perform wander movement based on agent's `wander_type`, enforce bounds, and
    apply movement energy cost.
    @param agent (Agent) agent to move
    """
    dx, dy = agent.get_movement()

    new_x = agent.obj.location.x + dx
    new_y = agent.obj.location.y + dy

    if new_x < X_BOUNDS[0] or new_x > X_BOUNDS[1]:
        filtered_list = [wander_t for wander_t in WANDER_TYPE if wander_t != agent.wander_type]
        agent.wander_type = np.random.choice(filtered_list)
        dx *= -1
    if new_y < Y_BOUNDS[0] or new_y > Y_BOUNDS[1]:
        filtered_list = [wander_t for wander_t in WANDER_TYPE if wander_t != agent.wander_type]
        agent.wander_type = np.random.choice(filtered_list)
        dy *= -1

    agent.obj.location.x += dx
    agent.obj.location.y += dy

    move_factor = 5

    agent.energy = max(0.0, agent.energy - ((agent.size ** 0.75) * (
            agent.speed ** 3) * move_factor) * ENERGY_SCALING)

def stay(agent):
    """
    Agent stays in place; apply a small energy penalty.
    @param agent (Agent) agent that stays
    """
    agent.energy -= 0.01

def reproduce(agent):
    """
    Trigger the agent to attempt reproduction using its internal logic.
    @param agent (Agent) agent attempting to reproduce
    """
    agent.attempt_reproduction()

def run(agent):
    """
    Move the agent away from nearby predators if any are within escape_radius.
    Energy cost is applied similar to other movement functions.
    """

    if agent.obj is None:
        return  # safety check

    ax, ay, _ = agent.obj.location

    # Find nearest predator within escape_radius
    nearest_pred = None
    min_dist_sq = agent.vision_radius ** 2

    for pred in agent.controller.predators:
        if pred.obj is None:
            continue

        dx = pred.obj.location.x - ax
        dy = pred.obj.location.y - ay
        dist_sq = dx*dx + dy*dy

        if dist_sq <= min_dist_sq:
            nearest_pred = pred
            min_dist_sq = dist_sq

    # If no predator nearby, do nothing (agent can wander or move toward food)
    if nearest_pred is None:
        return

    # Compute movement vector away from predator
    dx = ax - nearest_pred.obj.location.x
    dy = ay - nearest_pred.obj.location.y
    dist = math.hypot(dx, dy)

    if dist < 1e-6:  # predator on top of agent, pick random direction
        dx = random.uniform(-1, 1)
        dy = random.uniform(-1, 1)
        dist = math.hypot(dx, dy)

    # Normalize to step size
    step_size = (agent.speed) * 1.5
    dx = (dx / dist) * step_size
    dy = (dy / dist) * step_size

    # Apply movement with boundary checks
    new_x = ax + dx
    new_y = ay + dy

    if new_x < X_BOUNDS[0] or new_x > X_BOUNDS[1]:
        new_x = ax - dx
    if new_y < Y_BOUNDS[0] or new_y > Y_BOUNDS[1]:
        new_y = ay - dy

    agent.obj.location.x = new_x
    agent.obj.location.y = new_y

    # Apply energy cost like other movement functions
    move_factor = 5
    agent.energy = max(
        0.0,
        agent.energy - ((agent.size ** 0.75) * (agent.speed ** 3) * move_factor) * ENERGY_SCALING
    )
