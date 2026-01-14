import bpy
import sys
from pathlib import Path
sys.path.append(str((Path(__file__).resolve().parent.parent.parent.parent / 'src').resolve()))

from constants import GENERATION_LENGTH, AGENTS_PER_GEN, NUM_FOOD, FRAME_RATE, FRAME_DELAY, CYCLE_FRAME_LIMIT, PARENTS_TO_KEEP
from evolution import select_parents, spawn_next_generation
from logs import log_agents_for_cycle, log_starting_agents, log_generation_traits
from plane import create_biome
from spawn import spawn_food, spawn_agents, spawn_predators

class SimulationController:
    def __init__(self):
        self.biome = None
        self.agents = []
        self.predators = []
        self.food = []
        self.cycle_count = 0
        self.generation_count = 0
        self.cycle_frame_counter = 0
        self.pending_reset = False

    def start_sim(self):
        """
        Initialize the simulation: create biome, spawn agents, predators and food,
        and write the starting agents log.
        """
        self.biome = create_biome()
        self.agents = spawn_agents(self)
        self.predators = spawn_predators(self)
        self.food = spawn_food(NUM_FOOD)
        log_starting_agents(self)

    def next_cycle(self):
        """
        Advance the simulation to the next cycle. Handles generation transitions,
        respawning food, and cleaning up objects (graves, old agent objects).
        """

        print(f"Cycle {self.cycle_count}, Agents {len(self.agents)}")

        if self.cycle_count % GENERATION_LENGTH == 0:
            
            log_generation_traits(self)  
            self.generation_count += 1
            
            
            parents = select_parents(self.agents, PARENTS_TO_KEEP)

            for agent in self.agents:
                bpy.data.objects.remove(agent.obj, do_unlink=True)

            for predator in self.predators:
                predator.food_limit = 1
      
            self.agents.clear()
            
            new_agents = spawn_next_generation(self, parents, AGENTS_PER_GEN)
            self.agents.extend(new_agents)
            
            print(f"Starting generation {self.generation_count}")
        else: 
            for agent in self.agents: 
                agent.obj.location.x = agent.spawn_point[0]
                agent.obj.location.y = agent.spawn_point[1]

                agent.food_eaten = 0
                agent.age += 1
                agent.set_reproduction_status()   

            for predator in self.predators:
                predator.food_limit = 1
                predator.set_spawn()         

        # 2 — Respawn food for the new generation
        for food in self.food:
            bpy.data.objects.remove(food, do_unlink=True)

        self.food.clear()
        self.food.extend(spawn_food(NUM_FOOD))
           
        # 3 — Reset frame counter
        self.cycle_frame_counter = 0
    
        # Delete all graves
        for obj in list(bpy.data.objects):
            if obj.get("is_grave"):
                bpy.data.objects.remove(obj, do_unlink=True)


    def update_agents(self, scene, *args):
        """
        Blender frame handler: move agents on configured frame intervals.
        @param scene (bpy.types.Scene) current Blender scene passed by handler
        @return None
        """
        frame = scene.frame_current

        if len(self.agents) == 0:
            self.start_sim()
        
        if self.pending_reset:
            self.pending_reset = False
            bpy.context.scene.frame_set(0)
            return  # prevent movement logic on the reset frame
        
        # Only move every MOVE_INTERVAL frames
        if (frame % FRAME_RATE == 0) and (frame >= FRAME_DELAY):

            for agent in self.agents:
                agent.attempt_reproduction()
                agent.movement()

            for predator in self.predators:
                predator.movement()

            self.cycle_frame_counter += FRAME_RATE
                
            if self.cycle_frame_counter >= CYCLE_FRAME_LIMIT:
                # End of current cycle – bump cycle counter
                self.cycle_count += 1

                # 🔹 Log all *alive* agents for this cycle
                log_agents_for_cycle(self)

                # Move to the next cycle (reset positions, food, etc.)
                self.next_cycle()
                self.pending_reset = True  # schedule the frame reset
                
                return