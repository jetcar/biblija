"""Blender 5.2.1 LTS procedural 3D cel-shaded anime short film builder & renderer.

Chapter: 04-book-of-parables/03-gardener-and-algorithm
Title:   Притча 3. О садовнике и безупречном алгоритме
Format:  1280x720 @ 24 fps, 1008 frames (42.0 seconds), 6 scenes, ZERO voiceover.

Usage:
  blender --background --python tools/build_parable3_blender.py -- --mode preview
  blender --background --python tools/build_parable3_blender.py -- --mode render
"""
from __future__ import annotations

import argparse
import math
import os
import random
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

ROOT_DIR = Path(__file__).resolve().parent.parent
ANIME_DIR = ROOT_DIR / "anime" / "04-book-of-parables" / "03-gardener-and-algorithm"
BLEND_PATH = ANIME_DIR / "parable3.blend"
FRAMES_DIR = ANIME_DIR / "frames"
QA_DIR = Path(
    r"C:\Users\user\.gemini\antigravity\brain\5c969cec-69c1-4bdf-ae7c-a473968646d7\scratch\blender_qa"
)

FPS = 24
TOTAL_FRAMES = 1008  # 42.0 seconds
SET_B_X = 140.0      # Far outdoor garden X offset so Set A & Set B never see each other


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def setup_render_and_compositor(scene: bpy.types.Scene, samples: int = 16) -> None:
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = samples
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
    scene.render.resolution_percentage = 100
    scene.render.fps = FPS
    scene.frame_start = 1
    scene.frame_end = TOTAL_FRAMES
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"

    scene.view_settings.view_transform = "AgX"
    scene.view_settings.exposure = 0.15

    # World: deep cosmic indigo with procedural starfield
    world = bpy.data.worlds.new("CosmicWorld")
    scene.world = world
    nt = world.node_tree
    nt.nodes.clear()

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    sep_xyz = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tex_coord.outputs["Generated"], sep_xyz.inputs["Vector"])

    # Sky vertical gradient (deep indigo zenith -> warm horizon mist)
    sky_ramp = nt.nodes.new("ShaderNodeValToRGB")
    sky_ramp.color_ramp.elements[0].position = 0.0
    sky_ramp.color_ramp.elements[0].color = (0.015, 0.022, 0.065, 1.0)
    e1 = sky_ramp.color_ramp.elements.new(0.48)
    e1.color = (0.022, 0.032, 0.095, 1.0)
    sky_ramp.color_ramp.elements[-1].position = 1.0
    sky_ramp.color_ramp.elements[-1].color = (0.006, 0.009, 0.032, 1.0)
    nt.links.new(sep_xyz.outputs["Z"], sky_ramp.inputs["Fac"])

    # Crisp procedural starfield via Voronoi distance
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = 95.0
    nt.links.new(tex_coord.outputs["Generated"], vor.inputs["Vector"])

    star_ramp = nt.nodes.new("ShaderNodeValToRGB")
    star_ramp.color_ramp.elements[0].position = 0.0
    star_ramp.color_ramp.elements[0].color = (1.0, 0.94, 0.80, 1.0)
    star_ramp.color_ramp.elements[1].position = 0.055
    star_ramp.color_ramp.elements[1].color = (0.0, 0.0, 0.0, 1.0)
    nt.links.new(vor.outputs["Distance"], star_ramp.inputs["Fac"])

    mix_sky = nt.nodes.new("ShaderNodeMix")
    mix_sky.data_type = "RGBA"
    mix_sky.blend_type = "ADD"
    mix_sky.inputs["Factor"].default_value = 1.0
    nt.links.new(sky_ramp.outputs["Color"], mix_sky.inputs["A"])
    nt.links.new(star_ramp.outputs["Color"], mix_sky.inputs["B"])

    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = 1.15
    nt.links.new(mix_sky.outputs["Result"], bg.inputs["Color"])

    w_out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(bg.outputs["Background"], w_out.inputs["Surface"])

    # Blender 5.2 Compositor Node Group with Bloom Glare
    ng = bpy.data.node_groups.new("AnimeBloomComp", "CompositorNodeTree")
    scene.compositing_node_group = ng
    ng.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    rl = ng.nodes.new("CompositorNodeRLayers")
    gl = ng.nodes.new("CompositorNodeGlare")
    gl.inputs["Type"].default_value = "Bloom"
    gl.inputs["Quality"].default_value = "High"
    gl.inputs["Threshold"].default_value = 0.85
    gl.inputs["Strength"].default_value = 0.42
    gl.inputs["Size"].default_value = 0.62
    out = ng.nodes.new("NodeGroupOutput")
    ng.links.new(rl.outputs["Image"], gl.inputs["Image"])
    ng.links.new(gl.outputs["Image"], out.inputs["Image"])


# --- Anime Material Library ---

def make_outline_mat() -> bpy.types.Material:
    mat = bpy.data.materials.new("AnimeOutline")
    mat.use_backface_culling = True
    nt = mat.node_tree
    nt.nodes.clear()
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (0.015, 0.018, 0.045, 1.0)
    em.inputs["Strength"].default_value = 1.0
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def make_toon_mat(
    name: str,
    shadow_col: tuple[float, float, float],
    mid_col: tuple[float, float, float],
    hi_col: tuple[float, float, float],
    rim_col: tuple[float, float, float] | None = None,
    rim_strength: float = 0.35,
    emissive_boost: float = 0.0,
) -> bpy.types.Material:
    """Cel-shaded 3-band anime toon shader with optional Fresnel rim glow."""
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.72

    s2r = nt.nodes.new("ShaderNodeShaderToRGB")
    nt.links.new(bsdf.outputs["BSDF"], s2r.inputs["Shader"])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "LINEAR"
    ramp.color_ramp.elements[0].position = 0.08
    ramp.color_ramp.elements[0].color = (*shadow_col, 1.0)
    e1 = ramp.color_ramp.elements.new(0.24)
    e1.color = (*mid_col, 1.0)
    e2 = ramp.color_ramp.elements.new(0.62)
    e2.color = (*mid_col, 1.0)
    ramp.color_ramp.elements[-1].position = 0.72
    ramp.color_ramp.elements[-1].color = (*hi_col, 1.0)
    nt.links.new(s2r.outputs["Color"], ramp.inputs["Fac"])

    final_col = ramp.outputs["Color"]

    if rim_col is not None:
        lw = nt.nodes.new("ShaderNodeLayerWeight")
        lw.inputs["Blend"].default_value = 0.32
        rim_ramp = nt.nodes.new("ShaderNodeValToRGB")
        rim_ramp.color_ramp.elements[0].position = 0.52
        rim_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
        rim_ramp.color_ramp.elements[1].position = 0.85
        rim_ramp.color_ramp.elements[1].color = (*rim_col, 1.0)
        nt.links.new(lw.outputs["Facing"], rim_ramp.inputs["Fac"])

        mix_rim = nt.nodes.new("ShaderNodeMix")
        mix_rim.data_type = "RGBA"
        mix_rim.blend_type = "ADD"
        mix_rim.inputs["Factor"].default_value = rim_strength
        nt.links.new(final_col, mix_rim.inputs["A"])
        nt.links.new(rim_ramp.outputs["Color"], mix_rim.inputs["B"])
        final_col = mix_rim.outputs["Result"]

    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = 1.0 + emissive_boost
    nt.links.new(final_col, em.inputs["Color"])

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def make_glow_mat(name: str, color: tuple[float, float, float], strength: float = 5.0) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*color, 1.0)
    em.inputs["Strength"].default_value = strength
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def make_beam_mat(name: str, color: tuple[float, float, float], alpha: float = 0.08) -> bpy.types.Material:
    """Silky smooth additive-blended anime sunbeam cone shader (zero EEVEE dither noise!)."""
    mat = bpy.data.materials.new(name)
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "BLENDED"
    mat.use_backface_culling = False
    nt = mat.node_tree
    nt.nodes.clear()

    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.35
    # Facing is 1 at center, 0 at silhouette edges -> smooth soft-edged beam!
    inv = nt.nodes.new("ShaderNodeMath")
    inv.operation = "SUBTRACT"
    inv.inputs[0].default_value = 1.0
    nt.links.new(lw.outputs["Facing"], inv.inputs[1])

    pw = nt.nodes.new("ShaderNodeMath")
    pw.operation = "POWER"
    pw.inputs[1].default_value = 2.2
    nt.links.new(inv.outputs["Value"], pw.inputs[0])

    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = alpha
    nt.links.new(pw.outputs["Value"], mul.inputs[0])

    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*color, 1.0)
    em.inputs["Strength"].default_value = 1.8

    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(mul.outputs["Value"], mix.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix.inputs[1])
    nt.links.new(em.outputs["Emission"], mix.inputs[2])

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return mat


def add_anime_outline(obj: bpy.types.Object, outline_mat: bpy.types.Material, thickness: float = 0.014) -> None:
    if len(obj.data.materials) == 0:
        return
    obj.data.materials.append(outline_mat)
    mod = obj.modifiers.new("AnimeOutline", "SOLIDIFY")
    mod.thickness = thickness
    mod.offset = 1.0
    mod.use_flip_normals = True
    mod.material_offset = len(obj.data.materials) - 1


def link_obj(obj: bpy.types.Object, col: bpy.types.Collection) -> bpy.types.Object:
    col.objects.link(obj)
    return obj


# --- Sculpted 3D Geometry Helpers ---

def create_petal_mesh(
    name: str,
    length: float = 1.1,
    width: float = 0.42,
    cup: float = 0.14,
    curve_up: float = 0.22,
) -> bpy.types.Mesh:
    """Create a sculpted, curved, pointed anime lotus petal mesh rooted at (0,0,0) pointing +Y."""
    bm = bmesh.new()
    segs_l = 8
    segs_w = 4
    grid: list[list[bmesh.types.BMVert]] = []
    for i in range(segs_l + 1):
        u = i / segs_l  # 0 at base -> 1 at pointed tip
        # Organic lotus silhouette width profile
        half_w = width * 0.5 * math.sin(u * math.pi) ** 0.72 * (1.0 - 0.18 * u)
        y = u * length
        z_curve = curve_up * (u ** 1.7)
        row = []
        for j in range(segs_w + 1):
            v = (j / segs_w) * 2.0 - 1.0  # -1..1 across width
            x = v * half_w
            # Cupping across width (concave upward)
            z = z_curve + cup * (v * v) * math.sin(u * math.pi)
            row.append(bm.verts.new((x, y, z)))
        grid.append(row)

    for i in range(segs_l):
        for j in range(segs_w):
            bm.faces.new((grid[i][j], grid[i][j + 1], grid[i + 1][j + 1], grid[i + 1][j]))

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()
    return mesh


def create_sharp_crystal_petal_mesh(name: str, length: float = 0.46, width: float = 0.18) -> bpy.types.Mesh:
    """Rigid geometric diamond-shaped digital petal for the sterile algorithm flowers."""
    bm = bmesh.new()
    v0 = bm.verts.new((0.0, 0.0, 0.0))
    v1 = bm.verts.new((-width * 0.5, length * 0.45, 0.04))
    v2 = bm.verts.new((0.0, length * 0.45, -0.02))
    v3 = bm.verts.new((width * 0.5, length * 0.45, 0.04))
    v4 = bm.verts.new((0.0, length, 0.06))
    bm.faces.new((v0, v1, v2))
    bm.faces.new((v0, v2, v3))
    bm.faces.new((v1, v4, v2))
    bm.faces.new((v2, v4, v3))
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    return mesh


def create_box(name: str, size: tuple[float, float, float], loc: tuple[float, float, float], mat: bpy.types.Material, col: bpy.types.Collection) -> bpy.types.Object:
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=size, verts=bm.verts)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = loc
    obj.data.materials.append(mat)
    return link_obj(obj, col)


def create_cylinder(
    name: str,
    radius: float,
    depth: float,
    loc: tuple[float, float, float],
    mat: bpy.types.Material,
    col: bpy.types.Collection,
    segs: int = 12,
    rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> bpy.types.Object:
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=segs, radius1=radius, radius2=radius, depth=depth)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    obj = bpy.data.objects.new(name, mesh)
    obj.location = loc
    obj.rotation_euler = rot
    obj.data.materials.append(mat)
    return link_obj(obj, col)


def create_sphere(
    name: str,
    radius: float,
    loc: tuple[float, float, float],
    mat: bpy.types.Material,
    col: bpy.types.Collection,
    subdiv: int = 2,
) -> bpy.types.Object:
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=subdiv, radius=radius)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    obj = bpy.data.objects.new(name, mesh)
    obj.location = loc
    obj.data.materials.append(mat)
    return link_obj(obj, col)


# --- SET A: Night Workshop & Sterile Algorithm Grid (Scenes 1-3, f=1..480) ---

def build_set_a(col: bpy.types.Collection, mats: dict[str, bpy.types.Material]) -> dict[str, bpy.types.Object]:
    # Room floor, side walls, back wall with large starry window opening
    create_box("RoomFloor", (18.0, 16.0, 0.2), (0.0, 0.0, -0.1), mats["room_floor"], col)
    create_box("RoomCeiling", (18.0, 16.0, 0.2), (0.0, 0.0, 7.6), mats["room_wall"], col)
    create_box("WallLeft", (0.3, 16.0, 7.8), (-9.0, 0.0, 3.8), mats["room_wall"], col)
    create_box("WallRight", (0.3, 16.0, 7.8), (9.0, 0.0, 3.8), mats["room_wall"], col)

    # Back wall framed around wide starry window (y = 5.5)
    create_box("BackWallBottom", (18.0, 0.35, 1.5), (0.0, 5.5, 0.75), mats["room_wall"], col)
    create_box("BackWallTop", (18.0, 0.35, 1.4), (0.0, 5.5, 6.9), mats["room_wall"], col)
    create_box("BackWallLeft", (4.5, 0.35, 5.0), (-6.75, 5.5, 3.8), mats["room_wall"], col)
    create_box("BackWallRight", (4.5, 0.35, 5.0), (6.75, 5.5, 3.8), mats["room_wall"], col)
    # Window mullions
    for wx in (-2.2, 0.0, 2.2):
        create_box(f"MullionV_{wx}", (0.09, 0.14, 4.8), (wx, 5.5, 3.85), mats["console_dark"], col)
    for wz in (2.9, 4.6):
        create_box(f"MullionH_{wz}", (9.2, 0.14, 0.09), (0.0, 5.5, wz), mats["console_dark"], col)

    # Desk & futuristic holographic console
    create_box("DeskTop", (5.8, 3.0, 0.18), (0.0, 0.3, 1.05), mats["console_dark"], col)
    create_box("DeskBaseL", (0.35, 2.4, 1.0), (-2.5, 0.3, 0.5), mats["console_dark"], col)
    create_box("DeskBaseR", (0.35, 2.4, 1.0), (2.5, 0.3, 0.5), mats["console_dark"], col)
    # Glowing emitter pad on desk
    create_box("HoloPad", (3.6, 2.2, 0.06), (0.0, 0.3, 1.17), mats["gold_soft"], col)

    # Front control console with master crystal switch
    create_box("ControlBezel", (1.3, 0.55, 0.12), (0.0, -0.95, 1.16), mats["console_dark"], col)
    # Keycaps
    for kx in (-0.42, -0.26, 0.26, 0.42):
        create_box(f"Key_{kx}", (0.10, 0.14, 0.05), (kx, -0.98, 1.24), mats["cyan_glow"], col)

    # Master Control Crystal Switch (animated in Scene 3!)
    crystal_mat = make_glow_mat("MasterCrystalMat", (0.25, 0.85, 1.0), strength=7.0)
    crystal = create_sphere("MasterCrystal", 0.15, (0.0, -0.92, 1.36), crystal_mat, col, subdiv=1)
    crystal.scale = (0.85, 0.85, 1.45)
    add_anime_outline(crystal, mats["outline"], thickness=0.012)

    # Animate Master Crystal: steady cyan -> f=335..355 bright golden flash -> f=365 powers down
    c_em = crystal_mat.node_tree.nodes["Emission"]
    c_em.inputs["Color"].default_value = (0.22, 0.82, 1.0, 1.0)
    c_em.inputs["Strength"].default_value = 6.5
    c_em.inputs["Color"].keyframe_insert("default_value", frame=1)
    c_em.inputs["Strength"].keyframe_insert("default_value", frame=1)
    c_em.inputs["Color"].keyframe_insert("default_value", frame=332)
    c_em.inputs["Strength"].keyframe_insert("default_value", frame=332)
    # Warm golden release flash
    c_em.inputs["Color"].default_value = (1.0, 0.78, 0.28, 1.0)
    c_em.inputs["Strength"].default_value = 16.0
    c_em.inputs["Color"].keyframe_insert("default_value", frame=352)
    c_em.inputs["Strength"].keyframe_insert("default_value", frame=352)
    # Dimmed & released
    c_em.inputs["Color"].default_value = (0.20, 0.16, 0.12, 1.0)
    c_em.inputs["Strength"].default_value = 0.6
    c_em.inputs["Color"].keyframe_insert("default_value", frame=378)
    c_em.inputs["Strength"].keyframe_insert("default_value", frame=378)

    crystal.location = (0.0, -0.92, 1.36)
    crystal.keyframe_insert("location", frame=332)
    crystal.location = (0.0, -0.92, 1.24)  # Pressed down!
    crystal.keyframe_insert("location", frame=352)

    # --- 3x3 Golden Holographic Wireframe Matrix (shatters in Scene 3!) ---
    rng = random.Random(77)
    grid_beams: list[bpy.types.Object] = []
    xs = [-1.45, -0.48, 0.48, 1.45]
    ys = [-0.55, 0.30, 1.15]
    zs = [1.28, 2.35, 3.35]

    # Horizontal X bars
    for y in ys:
        for z in zs:
            b = create_cylinder(f"GridX_{y}_{z}", 0.014, 2.95, (0.0, y, z), mats["gold_grid"], col, segs=6, rot=(0.0, math.pi / 2, 0.0))
            grid_beams.append(b)
    # Horizontal Y bars
    for x in xs:
        for z in zs:
            b = create_cylinder(f"GridY_{x}_{z}", 0.014, 1.75, (x, 0.30, z), mats["gold_grid"], col, segs=6, rot=(math.pi / 2, 0.0, 0.0))
            grid_beams.append(b)
    # Vertical pillars
    for x in xs:
        for y in ys:
            b = create_cylinder(f"GridZ_{x}_{y}", 0.014, 2.10, (x, y, 2.32), mats["gold_grid"], col, segs=6)
            grid_beams.append(b)

    # Animate wireframe shattering cleanly at f=356..445
    for b in grid_beams:
        b.keyframe_insert("location", frame=1)
        b.keyframe_insert("rotation_euler", frame=1)
        b.keyframe_insert("scale", frame=1)
        b.keyframe_insert("location", frame=355)
        b.keyframe_insert("rotation_euler", frame=355)
        b.keyframe_insert("scale", frame=355)

        dx = rng.uniform(-1.6, 1.6)
        dy = rng.uniform(0.6, 2.6)
        dz = rng.uniform(0.9, 2.8)
        b.location = (b.location.x + dx, b.location.y + dy, b.location.z + dz)
        b.rotation_euler = (
            b.rotation_euler.x + rng.uniform(-1.8, 1.8),
            b.rotation_euler.y + rng.uniform(-1.8, 1.8),
            b.rotation_euler.z + rng.uniform(-1.8, 1.8),
        )
        b.scale = (0.01, 0.01, 0.01)
        end_f = rng.randint(415, 465)
        b.keyframe_insert("location", frame=end_f)
        b.keyframe_insert("rotation_euler", frame=end_f)
        b.keyframe_insert("scale", frame=end_f)

    # --- 9 Identical Geometric Mechanical Flowers inside the 3x3 grid ---
    c_petal_mesh = create_sharp_crystal_petal_mesh("MechPetalMesh", length=0.38, width=0.16)
    rebel_mat = make_glow_mat("RebelFlowerMat", (1.0, 0.78, 0.30), strength=5.0)
    rebel_em = rebel_mat.node_tree.nodes["Emission"]
    rebel_em.inputs["Color"].default_value = (1.0, 0.78, 0.30, 1.0)
    rebel_em.inputs["Color"].keyframe_insert("default_value", frame=1)
    rebel_em.inputs["Color"].keyframe_insert("default_value", frame=195)
    # Rebel flower warms into living rose-violet!
    rebel_em.inputs["Color"].default_value = (0.92, 0.42, 1.0, 1.0)
    rebel_em.inputs["Color"].keyframe_insert("default_value", frame=238)
    # Forced back to cold rigid gold-cyan!
    rebel_em.inputs["Color"].default_value = (0.45, 0.85, 1.0, 1.0)
    rebel_em.inputs["Color"].keyframe_insert("default_value", frame=265)
    rebel_em.inputs["Color"].default_value = (1.0, 0.78, 0.30, 1.0)
    rebel_em.inputs["Color"].keyframe_insert("default_value", frame=295)

    cell_xs = [-0.96, 0.0, 0.96]
    cell_ys = [-0.12, 0.72]
    # 6 bottom cells + 3 upper center cells = 9 identical clones
    clone_positions = [(x, y, 1.32) for x in cell_xs for y in cell_ys] + [(x, 0.30, 2.38) for x in cell_xs]

    rebel_root = None
    for idx, pos in enumerate(clone_positions):
        is_rebel = idx == 2  # Front-center-ish visible clone (0.0, -0.12, 1.32) -> actually idx 2 is (0.0, -0.12)
        if idx == 2:
            pos = (0.0, -0.12, 1.32)
        root = bpy.data.objects.new(f"MechFlower_{idx}", None)
        root.location = pos
        link_obj(root, col)

        stalk = create_cylinder(f"MechStalk_{idx}", 0.022, 0.48, (0.0, 0.0, 0.24), mats["gold_grid"], col, segs=6)
        stalk.parent = root

        crown = bpy.data.objects.new(f"MechCrown_{idx}", None)
        crown.location = (0.0, 0.0, 0.48)
        crown.parent = root
        link_obj(crown, col)

        p_mat = rebel_mat if is_rebel else mats["gold_flower"]
        for p_i in range(6):
            ang = p_i * (2.0 * math.pi / 6.0)
            p_obj = bpy.data.objects.new(f"MechPetal_{idx}_{p_i}", c_petal_mesh)
            p_obj.data.materials.append(p_mat)
            p_obj.parent = crown
            p_obj.rotation_euler = (0.0, 0.0, ang)
            link_obj(p_obj, col)

            # Mechanical metronome open/close every 24 frames (1.0s) during Scenes 1-2 (cupping UPWARD!)
            for f in range(1, 356, 24):
                p_obj.rotation_euler = (1.15, 0.0, ang)  # Rigidly closed pointing up
                p_obj.keyframe_insert("rotation_euler", frame=f)
                p_obj.rotation_euler = (0.35, 0.0, ang)  # Rigidly snapped open upward
                p_obj.keyframe_insert("rotation_euler", frame=f + 10)
                p_obj.rotation_euler = (0.35, 0.0, ang)
                p_obj.keyframe_insert("rotation_euler", frame=f + 14)

        if is_rebel:
            rebel_root = root
            # Rebel flower dares to lean & breathe organically at f=198..242, then gets snapped back!
            root.rotation_euler = (0.0, 0.0, 0.0)
            root.keyframe_insert("rotation_euler", frame=195)
            root.rotation_euler = (0.12, 0.24, 0.15)
            root.keyframe_insert("rotation_euler", frame=240)
            root.rotation_euler = (0.0, 0.0, 0.0)
            root.keyframe_insert("rotation_euler", frame=258)

        # Dissolve all rigid clones at f=356..410 when control is released
        root.scale = (1.0, 1.0, 1.0)
        root.keyframe_insert("scale", frame=355)
        root.scale = (0.01, 0.01, 0.01)
        root.keyframe_insert("scale", frame=405)

    # --- Corrective Laser Beams (Scene 2, f=240..274) ---
    laser_mat = make_glow_mat("LaserSnapMat", (1.0, 0.22, 0.35), strength=14.0)
    lasers = []
    for l_idx, lx in enumerate((-0.48, 0.48)):
        # Beam from grid top (lx, -0.12, 2.35) to rebel flower crown (0.0, -0.12, 1.80)
        p_top = Vector((lx, -0.12, 2.35))
        p_bot = Vector((0.0, -0.12, 1.80))
        mid = (p_top + p_bot) * 0.5
        vec = p_bot - p_top
        l_obj = create_cylinder(f"CorrectLaser_{l_idx}", 0.016, vec.length, mid, laser_mat, col, segs=6)
        l_obj.rotation_euler = vec.to_track_quat("Z", "Y").to_euler()
        l_obj.scale = (0.001, 0.001, 0.001)
        l_obj.keyframe_insert("scale", frame=1)
        l_obj.keyframe_insert("scale", frame=239)
        l_obj.scale = (1.0, 1.0, 1.0)
        l_obj.keyframe_insert("scale", frame=243)
        l_obj.keyframe_insert("scale", frame=268)
        l_obj.scale = (0.001, 0.001, 0.001)
        l_obj.keyframe_insert("scale", frame=276)
        lasers.append(l_obj)

    # --- 140 Real 3D Luminous Dandelion Seeds spiraling out the window (Scene 3, f=352..480) ---
    seed_mat = make_glow_mat("DandelionSeedMat", (1.0, 0.80, 0.32), strength=5.5)
    seed_mesh_bm = bmesh.new()
    bmesh.ops.create_icosphere(seed_mesh_bm, subdivisions=2, radius=0.032)
    seed_mesh = bpy.data.meshes.new("SeedGlowMesh")
    seed_mesh_bm.to_mesh(seed_mesh)
    seed_mesh_bm.free()
    seed_mesh.polygons.foreach_set("use_smooth", [True] * len(seed_mesh.polygons))
    seed_mesh.materials.append(seed_mat)

    for s_i in range(140):
        s_obj = bpy.data.objects.new(f"DandelionSeed_{s_i}", seed_mesh)
        link_obj(s_obj, col)
        sx = rng.uniform(-1.35, 1.35)
        sy = rng.uniform(-0.45, 1.05)
        sz = rng.uniform(1.30, 2.80)
        s_obj.location = (sx, sy, sz)
        s_obj.scale = (0.001, 0.001, 0.001)
        s_obj.keyframe_insert("scale", frame=1)
        f_birth = rng.randint(352, 385)
        s_obj.keyframe_insert("scale", frame=f_birth - 1)
        s_obj.keyframe_insert("location", frame=f_birth)
        s_obj.scale = (rng.uniform(0.7, 1.5),) * 3
        s_obj.keyframe_insert("scale", frame=f_birth + 10)

        # Midpoint swirling upward
        f_mid = f_birth + rng.randint(35, 55)
        s_obj.location = (
            sx * 1.15 + rng.uniform(-0.8, 0.8),
            sy + rng.uniform(1.6, 3.2),
            sz + rng.uniform(1.0, 2.4),
        )
        s_obj.keyframe_insert("location", frame=f_mid)

        # Streaming out through the starry rear window (y > 6.5)
        f_out = min(480, f_mid + rng.randint(40, 65))
        s_obj.location = (
            rng.uniform(-3.6, 3.6),
            rng.uniform(6.2, 9.5),
            rng.uniform(2.5, 5.8),
        )
        s_obj.keyframe_insert("location", frame=f_out)

    # Workshop lighting (cool indigo fill + warm golden hologram key)
    key_l = bpy.data.lights.new("WorkshopHoloKey", "POINT")
    key_l.energy = 140.0
    key_l.color = (1.0, 0.78, 0.42)
    key_l.shadow_soft_size = 0.8
    key_obj = bpy.data.objects.new("WorkshopHoloKey", key_l)
    key_obj.location = (0.0, 0.2, 2.8)
    link_obj(key_obj, col)
    # Dim & cool slightly during Scene 2, bloom warm in Scene 3
    key_l.energy = 150.0
    key_l.keyframe_insert("energy", frame=1)
    key_l.energy = 75.0
    key_l.color = (0.55, 0.72, 1.0)
    key_l.keyframe_insert("energy", frame=255)
    key_l.keyframe_insert("color", frame=255)
    key_l.energy = 240.0
    key_l.color = (1.0, 0.80, 0.40)
    key_l.keyframe_insert("energy", frame=370)
    key_l.keyframe_insert("color", frame=370)

    moon_l = bpy.data.lights.new("WindowMoonRim", "AREA")
    moon_l.energy = 220.0
    moon_l.color = (0.42, 0.58, 1.0)
    moon_l.size = 5.5
    moon_obj = bpy.data.objects.new("WindowMoonRim", moon_l)
    moon_obj.location = (0.0, 6.2, 4.3)
    moon_obj.rotation_euler = (math.radians(65), 0.0, math.pi)
    link_obj(moon_obj, col)

    return {"rebel": rebel_root, "crystal": crystal}


# --- SET B: Living Night-to-Dawn Wild Garden (Scenes 4-6, f=481..1008) ---

def build_set_b(col: bpy.types.Collection, mats: dict[str, bpy.types.Material]) -> dict[str, bpy.types.Object]:
    ox = SET_B_X
    rng = random.Random(303)

    # 1. Sculpted Organic 3D Hilly Soil Terrain (wide & smooth so no square edge ever shows!)
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=52, y_segments=52, size=48.0)
    for v in bm.verts:
        r = math.hypot(v.co.x, v.co.y)
        h = (
            0.35 * math.exp(-(r * r) / 6.0)
            + 0.30 * math.sin(v.co.x * 0.28) * math.cos(v.co.y * 0.25)
            + 0.12 * math.sin(v.co.x * 0.85 + v.co.y * 0.75)
            - 0.008 * max(0.0, r - 6.0) ** 1.4
        )
        v.co.z = h
    t_mesh = bpy.data.meshes.new("GardenTerrainMesh")
    bm.to_mesh(t_mesh)
    bm.free()
    t_mesh.polygons.foreach_set("use_smooth", [True] * len(t_mesh.polygons))
    terrain = bpy.data.objects.new("GardenTerrain", t_mesh)
    terrain.location = (ox, 0.0, 0.0)
    terrain.data.materials.append(mats["soil_toon"])
    link_obj(terrain, col)

    # Mossy anime stones & wild swaying grass tufts around the mound
    for r_i in range(14):
        ang = rng.uniform(0, 2 * math.pi)
        dist = rng.uniform(1.6, 5.8)
        rx = ox + math.cos(ang) * dist
        ry = math.sin(ang) * dist
        stone = create_sphere(f"Rock_{r_i}", rng.uniform(0.18, 0.52), (rx, ry, 0.12), mats["rock_toon"], col, subdiv=1)
        stone.scale = (rng.uniform(0.8, 1.5), rng.uniform(0.8, 1.4), rng.uniform(0.45, 0.75))
        add_anime_outline(stone, mats["outline"], thickness=0.015)

    # Wild grass blades swaying in wind
    blade_mesh = create_petal_mesh("GrassBladeMesh", length=0.65, width=0.09, cup=0.02, curve_up=0.14)
    blade_mesh.materials.append(mats["leaf_toon"])
    for g_i in range(55):
        ang = rng.uniform(0, 2 * math.pi)
        dist = rng.uniform(0.85, 4.6)
        gx = ox + math.cos(ang) * dist
        gy = math.sin(ang) * dist
        gz = 0.28 * math.exp(-(dist * dist) / 5.5) + 0.04
        g_obj = bpy.data.objects.new(f"Grass_{g_i}", blade_mesh)
        g_obj.location = (gx, gy, gz)
        yaw = rng.uniform(0, 2 * math.pi)
        g_obj.scale = (rng.uniform(0.6, 1.3),) * 3
        g_obj.rotation_euler = (1.15, 0.0, yaw)
        link_obj(g_obj, col)
        # Wind gust bend during Scene 4 (f=520..650), gentle sway during Scene 5-6
        g_obj.keyframe_insert("rotation_euler", frame=481)
        g_obj.rotation_euler = (0.55, 0.35, yaw)
        g_obj.keyframe_insert("rotation_euler", frame=575)
        g_obj.rotation_euler = (1.10, 0.05, yaw)
        g_obj.keyframe_insert("rotation_euler", frame=690)
        g_obj.rotation_euler = (1.02, -0.06, yaw)
        g_obj.keyframe_insert("rotation_euler", frame=860)
        g_obj.rotation_euler = (1.12, 0.04, yaw)
        g_obj.keyframe_insert("rotation_euler", frame=1008)

    # 2. Descending Hero Golden Seed (Scene 4, f=481..535) + Ground Ripple Ring
    hero_seed = create_sphere("HeroGoldenSeed", 0.075, (ox + 1.2, 0.8, 3.6), mats["gold_flower"], col, subdiv=2)
    hero_seed.keyframe_insert("location", frame=481)
    hero_seed.scale = (1.0, 1.0, 1.0)
    hero_seed.keyframe_insert("scale", frame=481)
    hero_seed.location = (ox, 0.0, 0.38)
    hero_seed.keyframe_insert("location", frame=530)
    hero_seed.scale = (0.01, 0.01, 0.01)
    hero_seed.keyframe_insert("scale", frame=542)

    # Expanding golden light ripple when seed touches earth
    bm_r = bmesh.new()
    bmesh.ops.create_circle(bm_r, cap_ends=False, radius=0.5, segments=32)
    bmesh.ops.extrude_edge_only(bm_r, edges=bm_r.edges[:])
    for v in bm_r.verts[32:]:
        v.co *= 1.12
    r_mesh = bpy.data.meshes.new("SeedRippleMesh")
    bm_r.to_mesh(r_mesh)
    bm_r.free()
    ripple = bpy.data.objects.new("SeedRipple", r_mesh)
    ripple.location = (ox, 0.0, 0.38)
    ripple.data.materials.append(mats["gold_grid"])
    link_obj(ripple, col)
    ripple.scale = (0.01, 0.01, 0.01)
    ripple.keyframe_insert("scale", frame=528)
    ripple.scale = (2.8, 2.8, 1.0)
    ripple.keyframe_insert("scale", frame=562)
    ripple.scale = (0.001, 0.001, 0.001)
    ripple.keyframe_insert("scale", frame=572)

    # 3. 180 Slanted 3D Rain Streaks (Scene 4, f=500..695)
    rain_mat = make_glow_mat("RainStreakMat", (0.62, 0.78, 1.0), strength=2.6)
    bm_rain = bmesh.new()
    bmesh.ops.create_cone(bm_rain, cap_ends=True, segments=4, radius1=0.007, radius2=0.007, depth=0.68)
    rain_mesh = bpy.data.meshes.new("RainStreakMesh")
    bm_rain.to_mesh(rain_mesh)
    bm_rain.free()
    rain_mesh.materials.append(rain_mat)

    for r_i in range(180):
        r_obj = bpy.data.objects.new(f"Rain_{r_i}", rain_mesh)
        link_obj(r_obj, col)
        rx = ox + rng.uniform(-5.5, 5.5)
        ry = rng.uniform(-4.5, 4.5)
        r_obj.rotation_euler = (0.0, math.radians(-16), 0.0)
        r_obj.scale = (0.001, 0.001, 0.001)
        r_obj.keyframe_insert("scale", frame=481)
        r_obj.keyframe_insert("scale", frame=505)
        r_obj.scale = (1.0, 1.0, 1.0)
        r_obj.keyframe_insert("scale", frame=515)
        r_obj.keyframe_insert("scale", frame=660)
        r_obj.scale = (0.001, 0.001, 0.001)
        r_obj.keyframe_insert("scale", frame=692)

        # Cycle falling motion across f=510..695
        phase = rng.randint(0, 18)
        for f in range(508 + phase, 696, 18):
            r_obj.location = (rx + 1.4, ry, rng.uniform(5.2, 6.8))
            r_obj.keyframe_insert("location", frame=f)
            r_obj.location = (rx - 0.6, ry, -0.2)
            r_obj.keyframe_insert("location", frame=f + 16)

    # 4. Two Fragile Side Sprouts with sculpted leaves (one wilts under storm wind!)
    sp_leaf_mesh = create_petal_mesh("SproutLeafMesh", length=0.34, width=0.14, cup=0.04, curve_up=0.06)
    sp_leaf_mesh.materials.append(mats["leaf_toon"])
    for sp_idx, (sx, sy, wilts) in enumerate([(-0.95, 0.25, True), (1.05, -0.30, False)]):
        sp_root = bpy.data.objects.new(f"SideSprout_{sp_idx}", None)
        sp_root.location = (ox + sx, sy, 0.26)
        link_obj(sp_root, col)
        stem = create_cylinder(f"SideStem_{sp_idx}", 0.020, 0.45, (0.0, 0.0, 0.22), mats["leaf_toon"], col, segs=8)
        stem.parent = sp_root
        for side_ang in (0.0, math.pi):
            lf = bpy.data.objects.new(f"SideLeaf_{sp_idx}_{side_ang:.1f}", sp_leaf_mesh)
            lf.parent = sp_root
            lf.location = (0.0, 0.0, 0.42)
            lf.rotation_euler = (0.45, 0.0, side_ang + sp_idx)
            link_obj(lf, col)
        sp_root.scale = (0.01, 0.01, 0.01)
        sp_root.keyframe_insert("scale", frame=530)
        sp_root.scale = (1.0, 1.0, 1.0)
        sp_root.keyframe_insert("scale", frame=575)
        sp_root.rotation_euler = (0.0, 0.0, 0.0)
        sp_root.keyframe_insert("rotation_euler", frame=555)
        if wilts:
            sp_root.rotation_euler = (0.25, 1.18, 0.0)  # Bent flat by storm!
            sp_root.keyframe_insert("rotation_euler", frame=615)
        else:
            sp_root.rotation_euler = (0.10, 0.45, 0.0)
            sp_root.keyframe_insert("rotation_euler", frame=595)
            sp_root.rotation_euler = (0.0, 0.08, 0.0)
            sp_root.keyframe_insert("rotation_euler", frame=660)

    # 5. HERO 3D GROWING & BLOOMING WILD LOTUS FLOWER (Scenes 4-6!)
    hero_root = bpy.data.objects.new("HeroLotusRoot", None)
    hero_root.location = (ox, 0.0, 0.35)
    link_obj(hero_root, col)

    # Hero growth & wind resilience animation
    hero_root.scale = (0.01, 0.01, 0.01)
    hero_root.keyframe_insert("scale", frame=530)
    hero_root.scale = (0.28, 0.28, 0.34)  # Emerges as fragile sprout in Scene 4
    hero_root.keyframe_insert("scale", frame=575)
    hero_root.scale = (0.36, 0.36, 0.44)
    hero_root.keyframe_insert("scale", frame=648)
    hero_root.scale = (1.05, 1.05, 1.08)  # Soars upward in Scene 5!
    hero_root.keyframe_insert("scale", frame=760)
    hero_root.scale = (1.12, 1.12, 1.14)
    hero_root.keyframe_insert("scale", frame=900)

    # Wind bend in Scene 4 -> stubbornly straightens -> gentle living sway in Scene 5-6
    hero_root.rotation_euler = (0.0, 0.0, 0.0)
    hero_root.keyframe_insert("rotation_euler", frame=540)
    hero_root.rotation_euler = (0.08, 0.42, 0.0)   # Pushed hard by wind
    hero_root.keyframe_insert("rotation_euler", frame=595)
    hero_root.rotation_euler = (0.02, 0.06, 0.0)   # Straightens firmly!
    hero_root.keyframe_insert("rotation_euler", frame=650)
    hero_root.rotation_euler = (-0.03, -0.04, 0.0)
    hero_root.keyframe_insert("rotation_euler", frame=820)
    hero_root.rotation_euler = (0.02, 0.03, 0.0)
    hero_root.keyframe_insert("rotation_euler", frame=1008)

    # Curved organic 3D stem (built with slight S-curve via bmesh)
    bm_st = bmesh.new()
    segs_s = 14
    ring_n = 10
    rings = []
    for i in range(segs_s + 1):
        u = i / segs_s
        z = u * 1.85
        cx = 0.09 * math.sin(u * math.pi)
        cy = 0.05 * math.sin(u * math.pi * 1.5)
        rad = 0.065 * (1.0 - 0.35 * u)
        ring = []
        for j in range(ring_n):
            a = j * 2.0 * math.pi / ring_n
            ring.append(bm_st.verts.new((cx + math.cos(a) * rad, cy + math.sin(a) * rad, z)))
        rings.append(ring)
    for i in range(segs_s):
        for j in range(ring_n):
            jn = (j + 1) % ring_n
            bm_st.faces.new((rings[i][j], rings[i][jn], rings[i + 1][jn], rings[i + 1][j]))
    st_mesh = bpy.data.meshes.new("HeroStemMesh")
    bm_st.to_mesh(st_mesh)
    bm_st.free()
    st_mesh.polygons.foreach_set("use_smooth", [True] * len(st_mesh.polygons))
    hero_stem = bpy.data.objects.new("HeroStem", st_mesh)
    hero_stem.data.materials.append(mats["leaf_toon"])
    add_anime_outline(hero_stem, mats["outline"], thickness=0.012)
    hero_stem.parent = hero_root
    link_obj(hero_stem, col)

    # 4 Sculpted Leaves unfurling from the stem
    leaf_mesh = create_petal_mesh("HeroLeafMesh", length=0.95, width=0.38, cup=0.08, curve_up=-0.12)
    for l_i in range(4):
        ang = l_i * (math.pi * 0.5) + 0.4
        l_obj = bpy.data.objects.new(f"HeroLeaf_{l_i}", leaf_mesh.copy())
        l_obj.data.materials.append(mats["leaf_toon"])
        add_anime_outline(l_obj, mats["outline"], thickness=0.011)
        l_obj.parent = hero_root
        l_obj.location = (0.04 * math.cos(ang), 0.04 * math.sin(ang), 0.55 + l_i * 0.22)
        link_obj(l_obj, col)
        l_obj.rotation_euler = (1.22, 0.0, ang)
        l_obj.keyframe_insert("rotation_euler", frame=640)
        l_obj.rotation_euler = (0.38 + 0.08 * (l_i % 2), 0.0, ang)
        l_obj.keyframe_insert("rotation_euler", frame=745 + l_i * 12)

    # Hero Flower Crown at top of stem (0, 0, 1.85)
    crown = bpy.data.objects.new("HeroLotusCrown", None)
    crown.location = (0.0, 0.0, 1.84)
    crown.parent = hero_root
    link_obj(crown, col)

    # Smooth Glowing Golden Stamen Core (pulses warmly as petals open!)
    core_mat = make_glow_mat("LotusCoreGlow", (1.0, 0.82, 0.32), strength=6.5)
    core = create_sphere("LotusCore", 0.20, (0.0, 0.0, 0.16), core_mat, col, subdiv=3)
    core.parent = crown
    core.scale = (0.25, 0.25, 0.25)
    core.keyframe_insert("scale", frame=660)
    core.scale = (1.05, 1.05, 0.82)
    core.keyframe_insert("scale", frame=830)

    # 18 Sculpted Curved Multi-Layered Lotus Petals (positive X pitch cups UPWARD like a real lotus!)
    outer_mesh = create_petal_mesh("OuterPetalMesh", length=1.28, width=0.52, cup=0.16, curve_up=0.24)
    mid_mesh = create_petal_mesh("MidPetalMesh", length=1.04, width=0.44, cup=0.15, curve_up=0.22)
    inner_mesh = create_petal_mesh("InnerPetalMesh", length=0.78, width=0.34, cup=0.14, curve_up=0.20)

    rings_cfg = [
        (7, outer_mesh, mats["petal_violet"], 675, 795, 1.38, 0.24, 0.02),
        (6, mid_mesh, mats["petal_rosegold"], 710, 825, 1.42, 0.52, 0.06),
        (5, inner_mesh, mats["petal_amber"], 745, 855, 1.46, 0.84, 0.10),
    ]
    for r_idx, (count, p_mesh, p_mat, f_open0, f_open1, pitch_closed, pitch_open, z_off) in enumerate(rings_cfg):
        for p_i in range(count):
            # Slight organic asymmetry so it feels alive, NOT robotic!
            yaw = p_i * (2.0 * math.pi / count) + r_idx * 0.48 + rng.uniform(-0.07, 0.07)
            p_obj = bpy.data.objects.new(f"HeroPetal_{r_idx}_{p_i}", p_mesh.copy())
            p_obj.data.materials.append(p_mat)
            add_anime_outline(p_obj, mats["outline"], thickness=0.010)
            p_obj.parent = crown
            p_obj.location = (0.0, 0.0, z_off)
            link_obj(p_obj, col)

            stagger = p_i * 6 + rng.randint(0, 5)
            p_obj.rotation_euler = (pitch_closed, 0.0, yaw)
            p_obj.keyframe_insert("rotation_euler", frame=1)
            p_obj.keyframe_insert("rotation_euler", frame=f_open0 + stagger)
            p_obj.rotation_euler = (pitch_open + rng.uniform(-0.06, 0.06), rng.uniform(-0.04, 0.04), yaw)
            p_obj.keyframe_insert("rotation_euler", frame=f_open1 + stagger)
            # Gentle living breath after bloom
            p_obj.rotation_euler = (pitch_open - 0.05, 0.0, yaw)
            p_obj.keyframe_insert("rotation_euler", frame=960)

    # 6. Volumetric-Look Smooth Additive Golden Starlight Sunbeam Cone (Scene 5-6, f=670..1008)
    beam_mat = make_beam_mat("StarlightBeamMat", (1.0, 0.82, 0.42), alpha=0.075)
    bm_cone = bmesh.new()
    bmesh.ops.create_cone(bm_cone, cap_ends=False, segments=48, radius1=2.6, radius2=0.55, depth=14.0)
    cone_mesh = bpy.data.meshes.new("SunbeamConeMesh")
    bm_cone.to_mesh(cone_mesh)
    bm_cone.free()
    cone_mesh.polygons.foreach_set("use_smooth", [True] * len(cone_mesh.polygons))
    beam = bpy.data.objects.new("StarlightSunbeam", cone_mesh)
    beam.location = (ox + 0.8, 0.2, 6.2)
    beam.rotation_euler = (0.0, math.radians(-10), 0.0)
    beam.data.materials.append(beam_mat)
    link_obj(beam, col)
    beam.scale = (0.001, 0.001, 0.001)
    beam.keyframe_insert("scale", frame=481)
    beam.keyframe_insert("scale", frame=668)
    beam.scale = (1.0, 1.0, 1.0)
    beam.keyframe_insert("scale", frame=720)
    beam.scale = (1.18, 1.18, 1.0)
    beam.keyframe_insert("scale", frame=1008)

    # 7. 120 Smooth Glowing Golden Pollen Sparks Rising From the Blooming Flower (Scene 5-6)
    pollen_mat = make_glow_mat("PollenSparkMat", (1.0, 0.84, 0.36), strength=6.5)
    bm_p = bmesh.new()
    bmesh.ops.create_icosphere(bm_p, subdivisions=2, radius=0.026)
    p_mesh = bpy.data.meshes.new("PollenMesh")
    bm_p.to_mesh(p_mesh)
    bm_p.free()
    p_mesh.polygons.foreach_set("use_smooth", [True] * len(p_mesh.polygons))
    p_mesh.materials.append(pollen_mat)

    for p_i in range(120):
        sp = bpy.data.objects.new(f"Pollen_{p_i}", p_mesh)
        link_obj(sp, col)
        ang = rng.uniform(0, 2 * math.pi)
        rad = rng.uniform(0.15, 1.65)
        px = ox + math.cos(ang) * rad
        py = math.sin(ang) * rad
        pz = rng.uniform(1.6, 2.5)
        sp.location = (px, py, pz)
        sp.scale = (0.001, 0.001, 0.001)
        sp.keyframe_insert("scale", frame=481)
        fb = rng.randint(690, 820)
        sp.keyframe_insert("scale", frame=fb - 1)
        sp.keyframe_insert("location", frame=fb)
        sp.scale = (rng.uniform(0.6, 1.4),) * 3
        sp.keyframe_insert("scale", frame=fb + 12)
        sp.location = (
            px + rng.uniform(-0.8, 1.2),
            py + rng.uniform(-0.8, 0.8),
            pz + rng.uniform(2.5, 5.8),
        )
        sp.keyframe_insert("location", frame=min(1008, fb + rng.randint(120, 210)))

    # 8. Outdoor Garden Lighting (stormy cool indigo -> warm golden dawn sunbeam!)
    g_key = bpy.data.lights.new("GardenDawnSun", "SPOT")
    g_key.energy = 250.0
    g_key.color = (0.45, 0.62, 1.0)
    g_key.spot_size = math.radians(52)
    g_key.spot_blend = 0.65
    g_key_obj = bpy.data.objects.new("GardenDawnSun", g_key)
    g_key_obj.location = (ox + 2.5, -1.5, 7.2)
    g_key_obj.rotation_euler = (math.radians(15), math.radians(18), 0.0)
    link_obj(g_key_obj, col)

    g_key.energy = 220.0
    g_key.color = (0.42, 0.58, 1.0)
    g_key.keyframe_insert("energy", frame=481)
    g_key.keyframe_insert("color", frame=481)
    g_key.keyframe_insert("energy", frame=660)
    g_key.keyframe_insert("color", frame=660)
    g_key.energy = 1200.0
    g_key.color = (1.0, 0.82, 0.48)
    g_key.keyframe_insert("energy", frame=735)
    g_key.keyframe_insert("color", frame=735)

    # Warm glow point light inside the blooming lotus
    f_light = bpy.data.lights.new("LotusInnerLight", "POINT")
    f_light.energy = 0.0
    f_light.color = (1.0, 0.78, 0.35)
    f_light.shadow_soft_size = 0.6
    f_l_obj = bpy.data.objects.new("LotusInnerLight", f_light)
    f_l_obj.location = (ox, 0.0, 2.35)
    link_obj(f_l_obj, col)
    f_light.keyframe_insert("energy", frame=660)
    f_light.energy = 260.0
    f_light.keyframe_insert("energy", frame=820)

    # Soft indigo moon rim light for Set B
    g_rim = bpy.data.lights.new("GardenMoonRim", "AREA")
    g_rim.energy = 240.0
    g_rim.color = (0.45, 0.55, 1.0)
    g_rim.size = 8.0
    g_rim_obj = bpy.data.objects.new("GardenMoonRim", g_rim)
    g_rim_obj.location = (ox - 5.0, 5.5, 5.5)
    g_rim_obj.rotation_euler = (math.radians(52), 0.0, math.radians(140))
    link_obj(g_rim_obj, col)

    return {"hero_root": hero_root}


# --- Cinematic 6-Scene Camera Rig (Track-To Target for Silk-Smooth Framing) ---

def build_camera(scene: bpy.types.Scene, col: bpy.types.Collection) -> None:
    cam_data = bpy.data.cameras.new("AnimeCamera")
    cam_data.lens = 38.0
    cam_data.clip_start = 0.05
    cam_data.clip_end = 250.0
    cam = bpy.data.objects.new("AnimeCamera", cam_data)
    link_obj(cam, col)
    scene.camera = cam

    target = bpy.data.objects.new("CamTarget", None)
    link_obj(target, col)

    trk = cam.constraints.new("TRACK_TO")
    trk.target = target
    trk.track_axis = "TRACK_NEGATIVE_Z"
    trk.up_axis = "UP_Y"

    ox = SET_B_X

    # Keyframe camera & target across all 6 scenes (instant cuts at scene boundaries!)
    # Format: (frame, cam_loc, target_loc, lens_mm)
    shots = [
        # Scene 1 (1..168): Wide slow dolly-in to the sterile 3x3 glowing cube garden
        (1,   (-3.6, -5.2, 3.0), (0.0, 0.3, 2.2), 36.0),
        (168, (-1.8, -3.5, 2.5), (0.0, 0.3, 2.15), 40.0),

        # Scene 2 (169..312): Tight dramatic close-up on the deviating flower + laser snap
        (169, (1.15, -2.15, 2.05), (0.0, -0.10, 1.78), 52.0),
        (245, (0.75, -1.75, 1.95), (0.0, -0.10, 1.80), 56.0),
        (312, (0.95, -2.05, 2.02), (0.0, -0.10, 1.80), 52.0),

        # Scene 3 (313..480): Sweep down to master crystal switch -> follow rising dandelion seeds out starry window
        (313, (-1.0, -2.45, 1.85), (0.0, -0.85, 1.35), 46.0),
        (362, (-0.7, -2.15, 1.75), (0.0, -0.85, 1.35), 46.0),
        (420, (-1.6, -3.40, 2.30), (0.0,  2.20, 2.90), 34.0),
        (480, (-0.8, -3.80, 2.60), (0.0,  5.50, 3.90), 32.0),

        # Scene 4 (481..648): Low ground-level outdoor garden — golden seed landing, rain, wind bending sprouts
        (481, (ox - 2.6, -3.6, 1.45), (ox + 0.3, 0.1, 1.45), 38.0),
        (535, (ox - 1.9, -2.7, 0.92), (ox,       0.0, 0.55), 44.0),
        (648, (ox - 1.5, -2.5, 0.95), (ox,       0.0, 0.72), 46.0),

        # Scene 5 (649..888): Hero upward circular orbit showing full blooming lotus + garden + starlight!
        (649, (ox - 3.2, -4.4, 1.85), (ox, 0.0, 1.55), 36.0),
        (745, (ox + 0.3, -4.8, 2.55), (ox, 0.0, 1.95), 36.0),
        (825, (ox + 3.4, -3.7, 3.10), (ox, 0.0, 2.10), 35.0),
        (888, (ox + 3.8, -3.4, 3.45), (ox, 0.0, 2.15), 34.0),

        # Scene 6 (889..1008): Graceful upward glide over the glowing wild garden toward the starry sky
        (889,  (ox + 3.8, -3.4, 3.45), (ox, 0.0, 2.15), 34.0),
        (955,  (ox + 3.2, -5.0, 3.90), (ox, 1.2, 3.15), 32.0),
        (1008, (ox + 2.4, -5.8, 4.30), (ox, 2.5, 4.80), 30.0),
    ]

    for f, cloc, tloc, lens in shots:
        cam.location = cloc
        target.location = tloc
        cam_data.lens = lens
        cam.keyframe_insert("location", frame=f)
        target.keyframe_insert("location", frame=f)
        cam_data.keyframe_insert("lens", frame=f)


def build_full_scene() -> bpy.types.Scene:
    clear_scene()
    scene = bpy.context.scene
    setup_render_and_compositor(scene, samples=16)

    root_col = scene.collection
    col_a = bpy.data.collections.new("SetA_Workshop")
    col_b = bpy.data.collections.new("SetB_Garden")
    col_cam = bpy.data.collections.new("Camera")
    root_col.children.link(col_a)
    root_col.children.link(col_b)
    root_col.children.link(col_cam)

    mats = {
        "outline": make_outline_mat(),
        "room_floor": make_toon_mat("RoomFloorMat", (0.02, 0.03, 0.06), (0.05, 0.07, 0.12), (0.10, 0.13, 0.21)),
        "room_wall": make_toon_mat("RoomWallMat", (0.025, 0.035, 0.075), (0.055, 0.075, 0.135), (0.11, 0.14, 0.23)),
        "console_dark": make_toon_mat("ConsoleDarkMat", (0.03, 0.035, 0.06), (0.08, 0.095, 0.14), (0.16, 0.19, 0.26), rim_col=(0.4, 0.6, 1.0), rim_strength=0.25),
        "gold_grid": make_glow_mat("GoldGridMat", (1.0, 0.68, 0.16), strength=2.8),
        "gold_soft": make_glow_mat("GoldSoftMat", (0.85, 0.56, 0.14), strength=1.1),
        "gold_flower": make_glow_mat("GoldFlowerMat", (1.0, 0.72, 0.20), strength=2.5),
        "cyan_glow": make_glow_mat("CyanGlowMat", (0.22, 0.82, 1.0), strength=5.0),
        "soil_toon": make_toon_mat("SoilToonMat", (0.02, 0.025, 0.05), (0.055, 0.06, 0.085), (0.12, 0.11, 0.12), rim_col=(0.35, 0.45, 0.85), rim_strength=0.18),
        "rock_toon": make_toon_mat("RockToonMat", (0.03, 0.04, 0.08), (0.08, 0.10, 0.16), (0.18, 0.20, 0.28), rim_col=(0.5, 0.65, 1.0), rim_strength=0.22),
        "leaf_toon": make_toon_mat("LeafToonMat", (0.03, 0.14, 0.10), (0.08, 0.34, 0.20), (0.22, 0.62, 0.34), rim_col=(0.55, 0.95, 0.55), rim_strength=0.38),
        "petal_violet": make_toon_mat("PetalVioletMat", (0.12, 0.07, 0.28), (0.34, 0.20, 0.68), (0.62, 0.44, 0.96), rim_col=(0.95, 0.72, 1.0), rim_strength=0.55, emissive_boost=0.35),
        "petal_rosegold": make_toon_mat("PetalRoseGoldMat", (0.28, 0.12, 0.32), (0.76, 0.38, 0.58), (1.0, 0.72, 0.58), rim_col=(1.0, 0.85, 0.55), rim_strength=0.60, emissive_boost=0.55),
        "petal_amber": make_toon_mat("PetalAmberMat", (0.55, 0.28, 0.08), (0.98, 0.66, 0.22), (1.0, 0.92, 0.58), rim_col=(1.0, 0.96, 0.75), rim_strength=0.65, emissive_boost=0.95),
    }

    build_set_a(col_a, mats)
    build_set_b(col_b, mats)
    build_camera(scene, col_cam)

    ANIME_DIR.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND_PATH))
    print(f"[BLENDER] Saved editable project: {BLEND_PATH}", flush=True)
    return scene


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["preview", "render"], default="preview")
    args = parser.parse_args(argv)

    scene = build_full_scene()

    if args.mode == "preview":
        QA_DIR.mkdir(parents=True, exist_ok=True)
        preview_frames = [90, 250, 410, 580, 810, 960]
        for f in preview_frames:
            scene.frame_set(f)
            out_path = QA_DIR / f"scene_f{f:04d}.png"
            scene.render.filepath = str(out_path)
            bpy.ops.render.render(write_still=True)
            print(f"[PREVIEW] Rendered {out_path}", flush=True)
    else:
        FRAMES_DIR.mkdir(parents=True, exist_ok=True)
        scene.render.filepath = str(FRAMES_DIR / "frame_")
        bpy.ops.render.render(animation=True)
        print(f"[RENDER] Finished all {TOTAL_FRAMES} frames in {FRAMES_DIR}", flush=True)


if __name__ == "__main__":
    main()
