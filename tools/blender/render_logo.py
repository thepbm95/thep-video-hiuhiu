"""Renders a 3D metal logo (text extruded and bevelled, 3-point light, a light sweep, a short
settle-in, a soft drop shadow) to a ProRes 4444 .mov with alpha, for the studio's logo overlay
(lane B4). Generic: the text, the font and the metal colours come from the command line; nothing of
a particular brand is built in.

Run (the GPU backend `opengl` is needed on AMD cards):

    blender -b --gpu-backend opengl --python tools/blender/render_logo.py -- ^
        --text "MI AN" --font <path to a .ttf with the text's letters> --out <out.mov>

Options after `--`: --face-hex, --bevel-hex, --side-hex, --shadow-hex (#RRGGBB), --samples
(EEVEE samples, 64), --frames (84 = 2.8 s at 30 fps), --work (folder for the PNG frames, default
next to --out), --ffmpeg (the ffmpeg binary, default `ffmpeg`), --test (renders 3 frames to
--work and stops: a quick check that the scene builds). Takes minutes per run at 84 frames.
"""

import argparse
import bmesh
import bpy
import math
import os
import subprocess
import sys
import time
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector

FPS = 30
WIDTH, HEIGHT = 1080, 1920
TEST_FRAMES = (20, 46, 75)


def srgb_to_linear(c):
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def hex_to_linear_rgba(hex_str, alpha=1.0):
    h = hex_str.lstrip("#")
    r = srgb_to_linear(int(h[0:2], 16) / 255.0)
    g = srgb_to_linear(int(h[2:4], 16) / 255.0)
    b = srgb_to_linear(int(h[4:6], 16) / 255.0)
    return (r, g, b, alpha)


def hex_to_linear_rgb(hex_str):
    r, g, b, _ = hex_to_linear_rgba(hex_str)
    return (r, g, b)


def parse_args(argv):
    parser = argparse.ArgumentParser(prog="render_logo.py")
    parser.add_argument("--text", required=True)
    parser.add_argument("--font", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--work")
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--frames", type=int, default=84)
    parser.add_argument("--face-hex", default="#D9DCE3")
    parser.add_argument("--bevel-hex", default="#F2F4F7")
    parser.add_argument("--side-hex", default="#5A6270")
    parser.add_argument("--shadow-hex", default="#0A0C10")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--test", action="store_true")
    return parser.parse_args(argv)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def make_metal(name, hex_str, metallic, roughness, coat=0.0):
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = hex_to_linear_rgba(hex_str)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Coat Weight"].default_value = coat
    bsdf.inputs["Coat Roughness"].default_value = 0.16
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def setup_world(scene):
    """A dark studio: a vertical gradient from the floor to a soft top light."""
    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = 1.0
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    cr = ramp.color_ramp
    cr.interpolation = "B_SPLINE"
    cr.elements[0].position = 0.0
    cr.elements[0].color = hex_to_linear_rgba("#0B0D11")
    cr.elements[1].position = 0.45
    cr.elements[1].color = hex_to_linear_rgba("#3A4150")
    top = cr.elements.new(0.70)
    top.color = hex_to_linear_rgba("#F2F4F8")
    nt.links.new(sep.outputs["Z"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])


def measure_cap_height(font):
    curve = bpy.data.curves.new("CapProbe", type="FONT")
    curve.body = "A"
    curve.font = font
    curve.size = 1.0
    curve.extrude = 0.0
    curve.bevel_depth = 0.0
    obj = bpy.data.objects.new("CapProbe", curve)
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.update()
    eo = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    me = eo.to_mesh()
    ys = [v.co.y for v in me.vertices]
    eo.to_mesh_clear()
    bpy.data.objects.remove(obj, do_unlink=True)
    bpy.data.curves.remove(curve, do_unlink=True)
    return max(ys) - min(ys), min(ys), max(ys)


def create_logo_mesh(scene, text, font_path, args):
    font = bpy.data.fonts.load(font_path)
    cap_h, y_min_cap, y_max_cap = measure_cap_height(font)
    curve = bpy.data.curves.new("LogoText", type="FONT")
    curve.body = text
    curve.font = font
    curve.size = 1.0
    curve.space_character = 1.05
    curve.align_x = "CENTER"
    curve.align_y = "BOTTOM_BASELINE"
    curve.resolution_u = 18
    curve.extrude = 0.10 * cap_h  # total depth 0.20 of the cap height
    curve.bevel_depth = 0.030 * cap_h
    curve.bevel_resolution = 4
    obj = bpy.data.objects.new("LogoMesh", curve)
    scene.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.convert(target="MESH")
    obj = bpy.context.view_layer.objects.active

    obj.data.materials.clear()
    obj.data.materials.append(make_metal("Logo_Face", args.face_hex, 0.76, 0.24, 0.15))
    obj.data.materials.append(make_metal("Logo_Bevel", args.bevel_hex, 0.86, 0.17, 0.12))
    obj.data.materials.append(make_metal("Logo_Side", args.side_hex, 0.58, 0.34))

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bm.normal_update()
    xs = [v.co.x for v in bm.verts]
    ys = [v.co.y for v in bm.verts]
    zs = [v.co.z for v in bm.verts]
    cx = 0.5 * (min(xs) + max(xs))
    cy = 0.5 * (y_min_cap + y_max_cap)
    cz = 0.5 * (min(zs) + max(zs))
    raw_w = max(xs) - min(xs)
    for f in bm.faces:
        nz = abs(f.normal.z)
        if nz > 0.985:
            f.material_index, f.smooth = 0, False  # front and back caps
        elif nz < 0.08:
            f.material_index, f.smooth = 2, True  # extruded sides
        else:
            f.material_index, f.smooth = 1, True  # bevel rim
    sharp = bm.edges.layers.bool.get("sharp_edge") or bm.edges.layers.bool.new("sharp_edge")
    thresh = math.radians(35.0)
    for e in bm.edges:
        is_sharp = False
        if len(e.link_faces) == 2:
            f0, f1 = e.link_faces
            if f0.material_index != f1.material_index and 0 in (f0.material_index, f1.material_index):
                is_sharp = True
            if e.calc_face_angle(0.0) > thresh:
                is_sharp = True
        e[sharp] = is_sharp
    # normalise the width to 4 units and stand the text upright, facing the camera (-Y)
    scale_f = 4.0 / raw_w
    matrix = (
        Matrix.Rotation(math.radians(90.0), 4, "X")
        @ Matrix.Scale(scale_f, 4)
        @ Matrix.Translation((-cx, -cy, -cz))
    )
    bmesh.ops.transform(bm, matrix=matrix, verts=bm.verts)
    bm.normal_update()
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    return obj, 4.0, cap_h * scale_f


def add_area_light(scene, name, az_deg, el_deg, dist, energy, color_hex, size_x, size_y):
    az, el = math.radians(az_deg), math.radians(el_deg)
    horiz = dist * math.cos(el)
    location = (horiz * math.sin(az), -horiz * math.cos(az), dist * math.sin(el))
    ldata = bpy.data.lights.new(name, type="AREA")
    ldata.shape = "RECTANGLE"
    ldata.size, ldata.size_y = size_x, size_y
    ldata.energy = energy
    ldata.color = hex_to_linear_rgb(color_hex)
    lobj = bpy.data.objects.new(name, ldata)
    lobj.location = location
    direction = Vector((0.0, 0.0, 0.0)) - Vector(location)
    lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(lobj)


def setup_camera_and_lights(scene, logo_w):
    cam_data = bpy.data.cameras.new("MainCam")
    cam_data.lens = 60.0
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.sensor_width = 36.0
    cam_data.clip_start, cam_data.clip_end = 0.1, 100.0
    target_px_w = 760.0  # the logo's resting width in a 1080 px frame
    vis_w = logo_w * (WIDTH / target_px_w)
    cam_dist = vis_w / (36.0 / 60.0)
    cam_data.shift_y = -(HEIGHT / 2 - 560.0) / WIDTH  # the logo sits 560 px from the top
    cam = bpy.data.objects.new("MainCam", cam_data)
    cam.location = (0.0, -cam_dist, 0.0)
    cam.rotation_euler = (math.radians(90.0), 0.0, 0.0)
    scene.collection.objects.link(cam)
    scene.camera = cam

    key = 1050.0
    add_area_light(scene, "KeyLight", -35.0, 30.0, 7.0, key, "#FFF6EC", 4.8, 3.2)
    add_area_light(scene, "FillLight", 45.0, -5.0, 7.5, key * 0.34, "#F4F6FA", 6.0, 4.0)
    add_area_light(scene, "RimLight", 140.0, 40.0, 6.5, key * 0.85, "#FFFFFF", 5.5, 1.6)

    sdata = bpy.data.lights.new("SweepLight", type="AREA")
    sdata.shape = "RECTANGLE"
    sdata.size, sdata.size_y = 0.42, 3.1
    sdata.color = hex_to_linear_rgb("#FFFFFF")
    sdata.energy = 0.0
    if hasattr(sdata, "spread"):
        sdata.spread = math.radians(28.0)
    sobj = bpy.data.objects.new("SweepLight", sdata)
    sobj.rotation_euler = (math.radians(82.0), math.radians(16.0), 0.0)
    scene.collection.objects.link(sobj)
    # one light sweeps across the letters between 1.25 s and 2.05 s
    for f in range(0, 84):
        t = f / FPS
        if 1.18 <= t <= 2.12:
            u = max(-0.12, min(1.12, (t - 1.25) / 0.80))
            env = math.sin(math.pi * (t - 1.18) / 0.94) ** 1.3
            sobj.location = (-2.45 + 4.90 * u, -2.2, 0.35)
            sdata.energy = 97.0 * env
        else:
            sobj.location = (-3.0 if t < 1.18 else 3.0, -2.2, 0.35)
            sdata.energy = 0.0
        sobj.keyframe_insert("location", frame=f)
        sdata.keyframe_insert("energy", frame=f)
    return cam, vis_w


def animate_logo(logo_obj, vis_w):
    """A settle-in of 2 s: the logo turns in from the side, rises 35 px and grows from 80 %."""
    px_to_world = vis_w / WIDTH
    start_dz = -35.0 * px_to_world
    for f in range(0, 84):
        t = f / FPS
        if t < 2.0:
            p = t / 2.0
            ease = 1.0 - (1.0 - p) ** 4
            base_yaw = -42.0 * ((1.0 - p) ** 3.6)
            overshoot = 1.15 * (math.sin(math.pi * p) ** 2) * (p**2.2) * (1.0 - p) * 6.5
            yaw_deg = base_yaw + overshoot
            pitch_deg = 12.0 * (1.0 - ease) + 6.5 * ease
            sc = 0.80 + 0.20 * ease
            dz = start_dz * (1.0 - ease)
        else:
            yaw_deg, pitch_deg, sc, dz = 0.0, 6.5, 1.0, 0.0
        logo_obj.location = (0.0, 0.0, dz)
        logo_obj.rotation_euler = (math.radians(pitch_deg), 0.0, math.radians(yaw_deg))
        logo_obj.scale = (sc, sc, sc)
        logo_obj.keyframe_insert("location", frame=f)
        logo_obj.keyframe_insert("rotation_euler", frame=f)
        logo_obj.keyframe_insert("scale", frame=f)


def setup_compositor(scene, shadow_hex):
    """A soft drop shadow under the logo (12 px down, 14 px blur, 30 % opacity) and a fade-in of
    the whole picture over the first 8 frames."""
    scene.render.use_compositing = True
    ng = bpy.data.node_groups.new("LogoCompositor", "CompositorNodeTree")
    ng.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    scene.compositing_node_group = ng
    rl = ng.nodes.new("CompositorNodeRLayers")
    out = ng.nodes.new("NodeGroupOutput")
    rgb = ng.nodes.new("CompositorNodeRGB")
    rgb.outputs["Color"].default_value = hex_to_linear_rgba(shadow_hex, 1.0)
    sh_mask = ng.nodes.new("CompositorNodeSetAlpha")
    sh_mask.inputs["Type"].default_value = "Apply Mask"
    sh_tr = ng.nodes.new("CompositorNodeTranslate")
    sh_tr.inputs["X"].default_value = 0.0
    sh_tr.inputs["Y"].default_value = -12.0
    sh_blur = ng.nodes.new("CompositorNodeBlur")
    sh_blur.inputs["Size"].default_value = (14.0, 14.0)
    sh_blur.inputs["Type"].default_value = "Gaussian"
    sh_blur.inputs["Extend Bounds"].default_value = True
    sh_op = ng.nodes.new("CompositorNodeSetAlpha")
    sh_op.inputs["Type"].default_value = "Apply Mask"
    sh_op.inputs["Alpha"].default_value = 0.295
    over = ng.nodes.new("CompositorNodeAlphaOver")
    over.inputs["Factor"].default_value = 1.0
    over.inputs["Straight Alpha"].default_value = False
    fade = ng.nodes.new("CompositorNodeSetAlpha")
    fade.inputs["Type"].default_value = "Apply Mask"
    for f in range(0, 84):
        u = min(f / 8.0, 1.0)
        fade.inputs["Alpha"].default_value = u * u * (3.0 - 2.0 * u)
        fade.inputs["Alpha"].keyframe_insert("default_value", frame=f)
    ng.links.new(rgb.outputs["Color"], sh_mask.inputs["Image"])
    ng.links.new(rl.outputs["Alpha"], sh_mask.inputs["Alpha"])
    ng.links.new(sh_mask.outputs["Image"], sh_tr.inputs["Image"])
    ng.links.new(sh_tr.outputs["Image"], sh_blur.inputs["Image"])
    ng.links.new(sh_blur.outputs["Image"], sh_op.inputs["Image"])
    ng.links.new(sh_op.outputs["Image"], over.inputs["Background"])
    ng.links.new(rl.outputs["Image"], over.inputs["Foreground"])
    ng.links.new(over.outputs["Image"], fade.inputs["Image"])
    ng.links.new(fade.outputs["Image"], out.inputs["Image"])


def configure_render(scene, samples, frames):
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = samples
    scene.render.resolution_x = WIDTH
    scene.render.resolution_y = HEIGHT
    scene.render.resolution_percentage = 100
    scene.render.fps = FPS
    scene.render.film_transparent = True
    scene.render.filter_size = 1.5
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    scene.render.image_settings.compression = 15
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = 0.05
    scene.frame_start = 0
    scene.frame_end = frames - 1


def encode(ffmpeg, frames_dir, out):
    """The PNG frames as one ProRes 4444 .mov with alpha (the overlay format the studio reads)."""
    subprocess.run(
        [
            ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-framerate", str(FPS), "-i", os.path.join(frames_dir, "logo_%04d.png"),
            "-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le", out,
        ],
        check=True,
    )  # fmt: skip


def main():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    args = parse_args(argv)
    out = os.path.abspath(args.out)
    work = os.path.abspath(args.work) if args.work else os.path.splitext(out)[0] + "_frames"
    os.makedirs(work, exist_ok=True)

    clear_scene()
    scene = bpy.context.scene
    configure_render(scene, args.samples, args.frames)
    setup_world(scene)
    logo_obj, logo_w, _ = create_logo_mesh(scene, args.text, args.font, args)
    cam, vis_w = setup_camera_and_lights(scene, logo_w)
    animate_logo(logo_obj, vis_w)
    setup_compositor(scene, args.shadow_hex)

    t0 = time.time()
    if args.test:
        for f in TEST_FRAMES:
            scene.frame_set(f)
            scene.render.filepath = os.path.join(work, f"logo_{f:04d}.png")
            bpy.ops.render.render(write_still=True)
        print(f"TEST_DONE {len(TEST_FRAMES)} frames in {time.time() - t0:.1f}s -> {work}")
        return
    for f in range(args.frames):
        scene.frame_set(f)
        scene.render.filepath = os.path.join(work, f"logo_{f:04d}.png")
        bpy.ops.render.render(write_still=True)
    encode(args.ffmpeg, work, out)
    print(f"RENDER_DONE {args.frames} frames in {time.time() - t0:.1f}s -> {out}")


if __name__ == "__main__":
    main()
