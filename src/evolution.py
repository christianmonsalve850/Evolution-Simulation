import sys
import random
import numpy as np

from pathlib import Path
from agent import Agent
from constants import MUTATION_RATE, MIN_SPEED, MAX_SPEED, MIN_SIZE, MAX_SIZE

sys.path.append(str((Path(__file__).resolve().parent.parent.parent.parent / 'src').resolve()))

from spawn import get_coords

SEED = 42

random.seed(SEED)
np.random.seed(SEED)

def zscore(x):
    """
    Compute z-score normalization of array-like `x`.
    Adds a small epsilon to standard deviation to avoid division by zero.
    @param x (np.array) input array
    @return np.array z-scored values
    """
    return (x - x.mean()) / (x.std() + 1e-8)

def select_parents(agents, num_parents):
    """
    Select `num_parents` agents probabilistically based on fitness.
    Fitness is computed from food eaten, energy, health, and offspring counts.
    @param agents (list[Agent]) population to select from
    @param num_parents (int) number of parents to choose
    @return list[Agent] selected parents
    """
    foods = np.array([a.food_eaten for a in agents], dtype=np.float32)
    energies = np.array([a.energy for a in agents], dtype=np.float32)
    healths = np.array([a.health for a in agents], dtype=np.float32)
    offsprings = np.array([a.num_offspring for a in agents], dtype=np.float32)

    z_food = zscore(foods)
    z_energy = zscore(energies)
    z_health = zscore(healths)
    z_offspring = zscore(offsprings)

    fitness_raw = (
        1.0 * z_food +
        0.5 * z_energy +
        0.5 * z_health +
        3.0 * z_offspring
    )

    weights = np.exp(fitness_raw)
    probs = weights / weights.sum()

    idx = np.random.choice(
        len(agents),
        size=num_parents,
        replace=False,
        p=probs
    )
    return [agents[i] for i in idx]

def mutate_trait(value, mutation_rate=0.05, min_val=0.1, max_val=2.0):
    """
    Apply multiplicative mutation to a trait value and clamp to [min_val, max_val].
    @param value (float) original trait value
    @param mutation_rate (float) relative mutation magnitude
    @return float mutated and clamped trait value
    """
    factor = 1 + random.uniform(-mutation_rate, mutation_rate)
    return min(max(value * factor, min_val), max_val)

def spawn_next_generation(controller, parents, num_agents):
    """
    Create the next generation of agents by inheriting traits from `parents`
    and applying mutations to traits and brain weights.
    @param controller (Controller) simulation controller for creating agents
    @param parents (list[Agent]) parent selection pool
    @param num_agents (int) number of new agents to spawn
    @return list[Agent] newly created agents
    """
    new_agents = []
    for i in range(num_agents):
        parent = random.choice(parents)
        speed = mutate_trait(parent.speed, MUTATION_RATE,
                              MIN_SPEED, MAX_SPEED)
        size = mutate_trait(parent.size, MUTATION_RATE,
                             MIN_SIZE, MAX_SIZE)
        vision = mutate_trait(parent.vision_radius, MUTATION_RATE,
                               1.0, 10.0)
        x, y = get_coords()
        agent = Agent(i, x, y, controller)

        # trait inheritance
        agent.speed = speed
        agent.size = size
        agent.vision_radius = vision
        agent.brain = parent.brain.clone()
        agent.brain.mutate_weights()

        agent.obj.scale = (size, size, size)
        agent.set_reproduction_status()

        # --- BRAIN INHERITANCE ---
        agent.brain = parent.brain.clone()
        # Optional: mutate NN weights slightly
        agent.brain.mutate_weights(rate=0.1, strength=0.1)

        try:
            agent.update_color()
        except Exception:
            pass
        new_agents.append(agent)
    return new_agents

def print_top_agents(agents, top_n=10):
    """
    Print a short summary of the top `top_n` agents sorted by food and energy.
    @param agents (list[Agent]) list of agents to evaluate
    @param top_n (int) number of top agents to print
    """
    agents = sorted(agents, key=lambda a: (a.food_eaten, a.energy), reverse=True)
    print(f"Top {top_n} Agents' Traits:")
    for i in range(min(top_n, len(agents))):
        agent = agents[i]
        print(f"Agent {agent.num}: Food Eaten = {agent.food_eaten}, Energy = {agent.energy}, Speed = {agent.speed:.2f}, Size = {agent.size:.2f}")