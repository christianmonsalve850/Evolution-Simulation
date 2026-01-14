import sys
from pathlib import Path
import random
import bpy

from constants import BIOME_SIZE

sys.path.append(str((Path(__file__).resolve().parent.parent.parent.parent / 'src').resolve()))

def create_agent(x, y):
    """
    Create the visual Blender object for this agent at (x, y).
    @param x (float) x-coordinate to place the agent
    @param y (float) y-coordinate to place the agent
    @return (bpy.types.Object) created Blender object for the agent
    """
    bpy.ops.mesh.primitive_uv_sphere_add(location=(x, y, 0))
    obj = bpy.context.object
    obj.scale = (0.3, 0.3, 0.3)

    return obj

def get_coords(biome_size=BIOME_SIZE):
    """
    Return a random coordinate positioned along the biome's perimeter edges.
    @param biome_size (float) size of the square biome
    @return tuple(float, float) (x, y) coordinate on the biome edge
    """
    half = biome_size / 2
    padded_half = half - 1

    edge = random.choice(["top", "bottom", "left", "right"])

    if edge == "top":
        x = random.uniform(-padded_half, padded_half)
        y = padded_half
    elif edge == "bottom":
        x = random.uniform(-padded_half, padded_half)
        y = -padded_half
    elif edge == "left":
        x = -padded_half
        y = random.uniform(-padded_half, padded_half)
    else:  # right
        x = padded_half
        y = random.uniform(-padded_half, padded_half)

    return (x, y)

def create_predator():
    """
    Create and return a visual predator Blender object at a random interior location.
    Predator objects are slightly larger and given a red material by default.
    @return (bpy.types.Object) created Blender predator object
    """
    half = BIOME_SIZE / 2
    padded_half = half - (BIOME_SIZE / 4)

    x = random.uniform(-padded_half, padded_half)
    y = random.uniform(-padded_half, padded_half)

    if bpy.context.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')

    bpy.ops.mesh.primitive_uv_sphere_add(location=(x, y, 0))
    obj = bpy.context.object
    obj.scale = (0.5, 0.5, 0.5)

    color = (1, 0, 0, 1)

    mat_name = f"PredatorMat"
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

    if obj.data.materials:
        obj.data.materials[0] = mat
    else:
        obj.data.materials.append(mat)  

    return obj
    
