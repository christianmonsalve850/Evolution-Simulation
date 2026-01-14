BIOME_SIZE = 50
NUM_AGENTS = 30
NUM_PREDATORS = 0
NUM_FOOD = 40
MAX_VISION_RADIUS = 10
MIN_VISION_RADIUS = 1
WANDER_TYPE = ['up_left', 'up_right', 'down_left', 'down_right']

X_BOUNDS = (- BIOME_SIZE / 2 + 1, BIOME_SIZE / 2 - 1)
Y_BOUNDS = (- BIOME_SIZE / 2 + 1, BIOME_SIZE / 2 - 1)

X_BOUNDS_TREE = (- BIOME_SIZE / 2 + 2, BIOME_SIZE / 2 - 2)
Y_BOUNDS_TREE = (- BIOME_SIZE / 2 + 2, BIOME_SIZE / 2 - 2)

FRAME_RATE = 4
FRAME_DELAY = 20

STEP_SIZE = 0.5

# Chance of an agent to reproduce
REPRODUCTION_PROBABILITY = 0.78

GENERATION_LENGTH = 5

# number of frames per cycle
CYCLE_FRAME_LIMIT = 500 

FOOD_ENERGY = 25
MUTATION_RATE = 0.1
MOVE_FACTOR = 5

MIN_SPEED = 0.1
MAX_SPEED = 2
MIN_SIZE = 0.3
MAX_SIZE = 0.7

NUM_GENERATIONS = 10

AGENTS_PER_GEN = 30
PARENTS_TO_KEEP = 10

ENERGY_SCALING = 2
BASE_ENERGY = 30
ENERGY_FACTOR = 50

ACTIONS = [
    "move_towards_food",
    "wander",
    "move_to_random_point",
    "stay",
    "reproduce",
    "run"
]