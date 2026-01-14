import sys
from pathlib import Path
import bpy
import math
from collections import deque
import heapq
from mathutils import Vector

sys.path.append(str((Path(__file__).resolve().parent.parent.parent.parent / 'src').resolve()))

GRID_SIZE = 1.0

def get_location(location, resolution=GRID_SIZE):
    """
    Convert a 3D location Vector into discrete grid coordinates using `resolution`.
    @param location (Vector) input location with .x and .y
    @param resolution (float) grid cell size
    @return tuple(int, int) grid coordinates (x_idx, y_idx)
    """
    return (int(location.x / resolution), int(location.y / resolution) )
   
def create_map(grid_size=GRID_SIZE):
    """
    Build a grid map that marks tree objects as obstacles for pathfinding.
    @param grid_size (float) cell resolution to use when mapping object radii
    @return dict mapping (x, y) grid coordinates to "obstacle"
    """
    #will mark trees as obstacles so the agents can avoid them
    grid = {}
    tree_obj = [obj for obj in bpy.data.objects if "tree" in obj.name]
    TREE_RADIUS = 3  #adjust to however big the tree is

    for tree in tree_obj:
        tx, ty, _ = tree.location

        min_x_coord = int((tx - TREE_RADIUS) / grid_size)
        max_x_coord = int((tx + TREE_RADIUS) / grid_size)
        min_y_coord = int((ty - TREE_RADIUS) / grid_size)
        max_y_coord = int((ty + TREE_RADIUS) / grid_size)

        for x in range(min_x_coord, max_x_coord + 1):
            for y in range(min_y_coord, max_y_coord + 1):
                grid[(x, y)] = "obstacle"  #mark as obstacle
    print(f"Created grid with {len(tree_obj)} obstacles.")
    return grid

def h(a, b):  #heuristic function for A* pathfinding (Euclidean distance)
    """
    Heuristic (Euclidean) distance between two grid cells `a` and `b`.
    Used by the A* algorithm as the admissible heuristic.
    @param a (tuple) grid coordinate (x, y)
    @param b (tuple) grid coordinate (x, y)
    @return float Euclidean distance
    """
    return math.hypot(b[0] - a[0], b[1] - a[1])

def find_path_a_star(start, end, grid_map):
    """
    Find a path from `start` to `end` using the A* algorithm on a discrete grid.
    `grid_map` is a dict of blocked grid cells (checked by coordinates).
    @param start (Vector) start location
    @param end (Vector) end location
    @param grid_map (dict) obstacle map keyed by grid coordinates
    @return list[Vector] path (vectors preserving z) or empty list if none found
    """
    start_node = get_location(start)
    end_node = get_location(end)    #goal node

    #priority queue
    open_list = [(0, 0, start_node)]  #(f_score, actual cost, node)

    #actual cost
    cost = {start_node: 0}

    #path
    came_from = {}

    while open_list:
        f_score, current_cost, current_node = heapq.heappop(open_list)

        if current_node == end_node:
            path = deque()
            temp = current_node
            while temp in came_from:
                x = temp[0] * GRID_SIZE
                y = temp[1] * GRID_SIZE
                path.appendleft(Vector((x, y, start.z)))
                temp = came_from[temp]
            path.append(Vector((end.x, end.y, start.z)))
            return list(path)

        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                if dx == 0 and dy == 0:
                    continue
                neighbor = (current_node[0] + dx, current_node[1] + dy)

                if neighbor in grid_map and grid_map[neighbor] == "obstacle":
                    continue

                cost_to_neighbor = 1.0 if dx == 0 or dy == 0 else math.sqrt(2)
                tentative_cost = current_cost + cost_to_neighbor

                if neighbor not in cost or tentative_cost < cost[neighbor]:
                    came_from[neighbor] = current_node
                    cost[neighbor] = tentative_cost
                    f_score = tentative_cost + h(neighbor, end_node)
                    heapq.heappush(open_list, (f_score, tentative_cost, neighbor))
    
    return []  # no path found