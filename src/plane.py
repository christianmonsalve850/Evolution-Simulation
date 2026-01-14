import bpy
import sys
import random
from pathlib import Path
import os
import mathutils
import math
import numpy as np

sys.path.append(str((Path(__file__).resolve().parent.parent.parent.parent / 'src').resolve()))
sys.path.append(str((Path(__file__).resolve().parent.parent).resolve()))

from constants import BIOME_SIZE, X_BOUNDS_TREE, Y_BOUNDS_TREE

trees = {"kalamansi": "kalamansi_tree.blend", 
         "mango": "mango_tree.blend", 
         "fire": "fire_tree.blend", 
         "pine": "pine_tree.blend", 
         "lemon": "lemon_tree.blend"}

def place_trees(num_trees, x_bounds, y_bounds):
    """
    Place `num_trees` random tree instances into the scene using asset .blend files.
    @param num_trees (int) number of tree instances to place
    @param x_bounds (tuple[float, float]) (min,max) x placement bounds
    @param y_bounds (tuple[float, float]) (min,max) y placement bounds
    @return None
    """
    for _ in range(num_trees):
        tree_key = np.random.choice(list(trees.keys()))
        file_name = trees[tree_key]
        tree_path = str((Path(__file__).resolve().parent.parent / "blender/assets" / file_name).resolve())

        # Load all objects from the .blend file
        with bpy.data.libraries.load(tree_path, link=False) as (data_from, data_to):
            data_to.objects = data_from.objects

        # Find the first real mesh object
        source_obj = None
        for obj in data_to.objects:
            if obj is not None and hasattr(obj.data, "polygons"):
                source_obj = obj
                break

        if source_obj is None:
            raise ValueError(f"No mesh object found in {file_name}")

        # Duplicate the tree object
        new_tree = source_obj.copy()
        new_tree.data = source_obj.data.copy()
        new_tree.parent = None  # <-- remove parent so no relationship lines
        bpy.context.collection.objects.link(new_tree)

        # Position and rotate
        new_tree.location = (
            random.uniform(x_bounds[0], x_bounds[1]),
            random.uniform(y_bounds[0], y_bounds[1]),
            0
        )
        new_tree.rotation_euler[2] = random.uniform(0, 2 * math.pi)

        scale_factor = random.uniform(0.7, 0.8)
        new_tree.scale = (scale_factor, scale_factor, scale_factor)

def create_camera_sun():
    """
    Create a default camera and sun light for the scene and link them.
    @return None
    """

    # Create camera
    cam_data = bpy.data.cameras.new(name="MyCamera")
    cam_obj = bpy.data.objects.new("MyCameraObject", cam_data)
    bpy.context.collection.objects.link(cam_obj)

    # Position and rotate
    cam_obj.location = (0, -70, 35)
    direction = mathutils.Vector((0, 0, 0)) - cam_obj.location
    cam_obj.rotation_euler = (
        math.radians(60),  # X
        math.radians(0),   # Y
        math.radians(0)    # Z
    )

    # Set as active camera
    bpy.context.scene.camera = cam_obj

    # Optional settings
    # cam_data.lens = 35
    # cam_data.sensor_width = 36

    # Create Sun light
    sun_data = bpy.data.lights.new(name="SunLight", type='SUN')
    sun_obj = bpy.data.objects.new(name="SunObject", object_data=sun_data)
    bpy.context.collection.objects.link(sun_obj)

    # Position and rotate
    sun_obj.location = (0, 0, 15)

    sun_data.energy = 2


def create_biome(size=BIOME_SIZE, thickness=1.0):
    """
    Creates a flat biome with a specified thickness that extends downward,
    so that the top of the biome is at z=0.
    """
    # Remove existing objects (optional)
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete()

    # Create a cube
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, 0))
    cube = bpy.context.active_object
    cube.name = "Biome"

    # Scale cube in x, y, z to match size and thickness
    cube.scale.x = size
    cube.scale.y = size
    cube.scale.z = thickness / 2

    # Move cube so top is at z=0
    cube.location.z = -thickness / 2

    # Give it a green material
    mat = bpy.data.materials.new(name="BiomeMaterial")
    mat.diffuse_color = (0.2, 0.8, 0.2, 1)
    cube.data.materials.append(mat)

    place_trees(num_trees=20, x_bounds=X_BOUNDS_TREE, y_bounds=Y_BOUNDS_TREE)
    create_camera_sun()

    return cube
