__all___ = ["Renderer"]

import math
from pathlib import Path
from typing import Iterable

from ..arguments import (
    CameraArgument,
    ObjectArgument,
    SoftRobotArgument,
    Vector3D,
)

try:
    import bpy
except ImportError:
    print("bpy cannot be imported")


def create_material_with_texture(
    name: str,
    texture,
    specular: float,
    reflectance: float,
    shininess: float,
):
    mat = bpy.data.materials.new(name=name)
    mat.specular_intensity = specular
    mat.metallic = reflectance
    mat.roughness = 1 - shininess
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links

    for node in nodes:
        nodes.remove(node)

    output = nodes.new(type='ShaderNodeOutputMaterial')
    principled = nodes.new(type='ShaderNodeBsdfPrincipled')

    links.new(principled.outputs['BSDF'], output.inputs['Surface'])

    tex_coord = nodes.new(type='ShaderNodeTexCoord')
    tex_node = nodes.new(type='ShaderNodeTexImage')
    tex_node.image = texture.image
    mapping = nodes.new(type='ShaderNodeMapping')
    mapping.inputs['Scale'].default_value = (
        texture.repeat_x, texture.repeat_y, 1
    )
    links.new(tex_coord.outputs['UV'], mapping.inputs['Vector'])
    links.new(mapping.outputs['Vector'], tex_node.inputs['Vector'])
    links.new(tex_node.outputs['Color'], principled.inputs['Base Color'])

    return mat


def create_texture_from_image(
    name: str,
    file_path: Path,
    texrepeat: tuple[float, float] = (1, 1),
):
    img = bpy.data.images.load(str(file_path))
    tex = bpy.data.textures.new(name, type='IMAGE')
    tex.image = img
    tex.extension = 'REPEAT'
    tex.repeat_x = texrepeat[0]
    tex.repeat_y = texrepeat[1]
    return tex


def create_material_with_color(
    name: str,
    color: tuple[float, float, float, float] = (0.9, 0.9, 0.9, 1.0),
    specular_intensity: float = 0.8,
):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = False
    mat.diffuse_color = color
    mat.specular_intensity = specular_intensity
    return mat


class Renderer:

    def __init__(
        self,
        softrobot_config: SoftRobotArgument,
        object_configs: Iterable[ObjectArgument],
        camera_configs: list[CameraArgument],
        resolution: tuple[int, int] = (960, 640),
        render_border: tuple[float, float, float, float] = (0, 1, 0, 1),
        light_position: Vector3D = (0, 0, 10),
        light_rotation: Vector3D = (0, 0, 0),
        light_energy: float = 500,
        plane_size: float = 20,
        plane_position: Vector3D = (0, 0, 0),
        plane_rotation: Vector3D = (0, 0, 0),
        plane_texture: Path | None = None,
        has_wall: bool = False,
        wall_texture: Path = Path("scene_assets/textures/gray_wall.png"),
    ) -> None:

        self._setup_environment(
            resolution,
            render_border,
            light_position,
            light_rotation,
            light_energy,
            plane_size,
            plane_position,
            plane_rotation,
            plane_texture,
            has_wall,
            wall_texture,
        )
        self._cameras = [self._setup_camera(i) for i in camera_configs]
        self._softrobot = self._setup_softrobot(softrobot_config)
        self._objects = [self._setup_object(i) for i in object_configs]

    def _setup_environment(
        self,
        resolution: tuple[int, int],
        render_border: tuple[float, float, float, float],
        light_position: Vector3D,
        light_rotation: Vector3D,
        light_energy: float,
        plane_size: float,
        plane_position: Vector3D,
        plane_rotation: Vector3D,
        plane_texture: Path | None,
        has_wall: bool,
        wall_texture: Path,
    ) -> None:
        # Clear current scene
        bpy.ops.object.select_all(action='SELECT')
        bpy.ops.object.delete()

        # Get or create world
        world = bpy.data.worlds[0]

        # Ensure scene has a world setting
        bpy.context.scene.world = world

        # Set background color (using node system, applicable for Blender 2.8+)
        world.use_nodes = True
        background_node = world.node_tree.nodes.get('Background')
        # RGBA
        background_node.inputs['Color'].default_value = (1.0, 1.0, 1.0, 1.0)

        # Create top environment light
        bpy.ops.object.light_add(
            type='POINT',
            align='WORLD',
            location=light_position,
        )
        light = bpy.context.object
        light.data.energy = light_energy
        light.data.color = (0.8, 0.8, 0.8)
        light.rotation_euler = tuple(map(math.radians, light_rotation))

        # plane settings
        bpy.ops.mesh.primitive_plane_add(
            size=plane_size,
            enter_editmode=False,
            align='WORLD',
            location=plane_position,
        )
        plane = bpy.context.object
        plane.name = "GroundPlane"
        plane.rotation_euler = tuple(map(math.radians, plane_rotation))
        if plane_texture is not None:
            texture = create_texture_from_image(
                "PlaneTexture",
                plane_texture,
                (30, 30),
            )
            material = create_material_with_texture(
                "GroundMaterial",
                texture,
                0.0,
                0.0,
                0.0,
            )
            plane.data.materials.append(material)

        if has_wall:
            texture = create_texture_from_image(
                "WallTexture",
                wall_texture,
                texrepeat=(30, 30),
            )
            material = create_material_with_texture(
                "WallMaterial",
                texture,
                0.8,
                0.0,
                0.3,
            )
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, -1, 5))
            wall = bpy.context.active_object
            wall.name = "WallBack"
            wall.scale = (5, 0.1, 10)
            wall.data.materials.append(material)
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-1.5, 0, 5))
            wall = bpy.context.active_object
            wall.name = "WallLeft"
            wall.scale = (0.1, 5, 10)
            wall.data.materials.append(material)
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(1.5, 0, 5))
            wall = bpy.context.active_object
            wall.name = "WallRight"
            wall.scale = (0.1, 5, 10)
            wall.data.materials.append(material)

        # scene settings
        scene = bpy.context.scene
        scene.render.engine = 'CYCLES'  # Headless server rendering
        scene.cycles.device = 'CPU'
        scene.cycles.samples = 16
        scene.eevee.use_gtao = True  # Enable AO. (AO is off by default)
        scene.render.image_settings.file_format = 'PNG'  # Save format png
        scene.render.image_settings.color_mode = 'RGB'  # Save RGB channels,
        scene.render.image_settings.color_depth = '8'  # 8-bit color
        # Use sRGB color format for window display
        scene.display_settings.display_device = 'sRGB'
        # Use Filmic color transform for window display
        scene.view_settings.view_transform = 'Filmic'
        # For saving images
        scene.sequencer_colorspace_settings.name = 'Filmic sRGB'
        scene.render.film_transparent = False  # Non-transparent background
        scene.render.resolution_x, scene.render.resolution_y = resolution
        scene.eevee.taa_render_samples = 2
        scene.eevee.taa_samples = 0
        scene.eevee.gi_diffuse_bounces = 0
        scene.render.use_border = True
        scene.render.border_min_x = render_border[0]
        scene.render.border_min_y = render_border[2]
        scene.render.border_max_x = render_border[1]
        scene.render.border_max_y = render_border[3]
        scene.render.use_crop_to_border = True

    def _setup_camera(self, config: CameraArgument) -> None:

        bpy.ops.object.camera_add(location=config.position)
        # Get the newly created camera object and set it as render camera
        camera = bpy.context.object
        camera.name = config.name
        bpy.context.scene.camera = bpy.context.object

        camera.data.lens = 16 / math.tan(math.radians(config.fov / 2))

        target_name = f"{camera.name}_Target"
        bpy.ops.object.empty_add(
            type='PLAIN_AXES',
            location=config.look_at_position,
        )
        target = bpy.context.object
        target.name = target_name

        constraint = camera.constraints.new('TRACK_TO')
        constraint.target = target
        constraint.track_axis = 'TRACK_NEGATIVE_Z'
        constraint.up_axis = "UP_Y"
        return camera

    def _load_obj(self, path: str):
        if path.lower().endswith('.obj'):
            bpy.ops.wm.obj_import(filepath=path)
        elif path.lower().endswith('.glb'):
            bpy.ops.import_scene.gltf(filepath=path)
            for obj in bpy.context.selected_objects:
                if obj.name == "world":
                    bpy.data.objects.remove(obj, do_unlink=True)
        elif path.lower().endswith('.stl'):
            bpy.ops.wm.stl_import(filepath=path)
        if len(bpy.context.selected_objects) > 1:
            bpy.context.view_layer.objects.active = \
                bpy.context.selected_objects[0]
            bpy.ops.object.join()
        return bpy.context.selected_objects[0]

    def _build_softrobot_from_curve(
        self, config: SoftRobotArgument, curve_obj
    ):
        """Build the renderer."""
        curve_data = curve_obj.data
        nurbs_spline = curve_data.splines[0]
        color = (0.45, 0.39, 1, 1)
        curve_data.resolution_u = 12  # total segments of curve
        curve_data.bevel_depth = 0.02  # global thickness

        # Set point positions
        for i, point in enumerate(nurbs_spline.points):
            if config.head_tapered and i > 0.75 * (n := config.num_elements):
                point.radius = 1.5 + (0.5 - 1.4) * \
                    (i - int(0.75 * n)) / (n - int(0.75 * n) - 1)
            else:
                point.radius = 1.5  # local thickness scale

        # Create curve object
        softrobot = bpy.data.objects.new('SoftRobot', curve_data)
        bpy.context.collection.objects.link(softrobot)

        # Create material
        material = bpy.data.materials.new(name="SoftRobotMeterial")
        material.use_nodes = True

        nodes = material.node_tree.nodes
        links = material.node_tree.links

        # Clear default nodes
        for node in nodes:
            nodes.remove(node)

        # Create gradient texture node
        gradient_texture_node = nodes.new(type="ShaderNodeTexGradient")
        gradient_texture_node.gradient_type = 'LINEAR'
        # Create color ramp node
        color_ramp_node = nodes.new(type="ShaderNodeValToRGB")
        color_ramp_node.color_ramp.elements[0].color = (0, 0, 0, 1)  # Black
        color_ramp_node.color_ramp.elements[1].color = color
        # Create Principled BSDF node
        bsdf_node = nodes.new(type="ShaderNodeBsdfPrincipled")
        bsdf_node.inputs["Base Color"].default_value = color
        # Create material output node
        output_node = nodes.new(type="ShaderNodeOutputMaterial")

        # Connect nodes
        links.new(color_ramp_node.inputs[0], gradient_texture_node.outputs[0])
        links.new(bsdf_node.inputs["Base Color"], color_ramp_node.outputs[0])
        links.new(output_node.inputs["Surface"], bsdf_node.outputs[0])

        # Apply material to curve object
        softrobot.data.materials.append(material)

        return softrobot

    def _build_softrobot_from_asset(
        self, config: SoftRobotArgument, curve_obj
    ):
        obj = self._load_obj(str(config.asset.value))
        obj.name = "SoftRobot"

        scale = [-i for i in config.size]
        assert all(i > 0 for i in scale), "only support for scale"
        obj.scale = (scale[1], scale[1], scale[0])
        obj.location = (0, 0, 0)
        obj.rotation_euler = (0, 0, 0)

        curve_modifier = obj.modifiers.new(name="Curve", type='CURVE')
        curve_modifier.object = curve_obj
        curve_modifier.deform_axis = 'POS_Z'

        return curve_obj

    def _setup_softrobot(self, config: SoftRobotArgument):
        # set the cursor position to be the world center position
        # for the curve position is relative to the cursor,
        # but not world center
        bpy.context.scene.cursor.location = (0, 0, 0)
        bpy.ops.curve.primitive_nurbs_curve_add()
        curve_obj = bpy.context.active_object
        curve_data = curve_obj.data
        nurbs_spline = curve_data.splines[0]
        curve_obj.name = "SoftRobotCurve"
        nurbs_spline.type = 'POLY'
        nurbs_spline.order_u = 2
        nurbs_spline.order_v = 2
        assert config.num_elements >= (ori := len(nurbs_spline.points))
        # points num = end-points num, which be element num + 1
        nurbs_spline.points.add(1 + config.num_elements - ori)

        if config.asset is None:
            return self._build_softrobot_from_curve(config, curve_obj)
        return self._build_softrobot_from_asset(config, curve_obj)

    def _setup_object(self, config: ObjectArgument):
        bpy.ops.object.select_all(action='DESELECT')

        obj = self._load_obj(str(config.asset.value))
        obj.name = config.asset.name

        # must init the args
        obj.scale = (1, 1, 1)
        obj.rotation_euler = (0, 0, 0)
        obj.location = (0, 0, 0)

        # To align with MuJoCo, the reference point is no longer moved to the geometric center.
        # This will make the position setting unintuitive,
        # because users will not know where the reference point is located.
        # move reference point to geometric center
        # min_coordinate = [min(v[i] for v in obj.bound_box) for i in range(3)]
        # max_coordinate = [max(v[i] for v in obj.bound_box) for i in range(3)]
        # geometric_center = [(min_coordinate[i] + max_coordinate[i]) / 2
        #                     for i in range(3)]
        # obj.location = tuple(map(lambda x: -x, geometric_center))
        # bpy.ops.object.transform_apply(location=True)

        min_coordinate = [min(v[i] for v in obj.bound_box) for i in range(3)]
        max_coordinate = [max(v[i] for v in obj.bound_box) for i in range(3)]
        keep_ratio = isinstance(config.size, (int, float))
        size = [config.size] * 3 if keep_ratio else config.size
        bbox_size = [max_coordinate[i] - min_coordinate[i] for i in range(3)]
        base_size = [max(bbox_size)] * 3 if keep_ratio else bbox_size
        obj.scale = [i / j if i > 0 else -i for i, j in zip(size, base_size)]
        bpy.ops.object.transform_apply(scale=True)

        # obj.rotation_euler = tuple(map(math.radians, (90,0,0)))
        # bpy.ops.object.transform_apply(rotation=True)

        color = (1, 0, 0) if config.color is None else config.color
        if config.color is not None or not obj.data.materials:
            obj.data.materials.clear()
            material = bpy.data.materials.new(name="MyMaterial")
            material.diffuse_color = (*color, 1.0)
            obj.data.materials.append(material)
        if config.texture is not None:
            texture = create_texture_from_image(
                "ObjectTexture",
                Path(config.texture),
                (1, 1),
            )
            material = create_material_with_texture(
                "ObjectMaterial",
                texture,
                0.8,
                0.0,
                0.3,
            )
            obj.data.materials.clear()
            obj.data.materials.append(material)
        return obj

    def add_surface(
        self,
        position: Vector3D,
        rotation: Vector3D = (0, 0, 0),
        scale: Vector3D = (1, 1, 1),
        color: Vector3D = (0, 0, 0),
    ) -> None:
        bpy.ops.mesh.primitive_plane_add(
            size=0.1,
            enter_editmode=False,
            align='WORLD',
            location=position,
        )
        plane = bpy.context.object
        plane.name = "TargetPlane"
        plane.rotation_euler = tuple(map(math.radians, rotation))
        plane.scale = scale
        plane.location = position
        material = bpy.data.materials.new(name="TargetPlaneMaterial")
        material.diffuse_color = color + (1.0, )  # Set to white
        plane.data.materials.append(material)

    def render(
        self,
        softrobot_element_positions: Iterable[Vector3D],
        object_positions: Iterable[Vector3D],
        object_rotations: Iterable[Vector3D],
        output_path: Path,
        image_name: str = "frame",
    ) -> dict[str:Path]:
        for point, position in zip(
            self._softrobot.data.splines[0].points,
            softrobot_element_positions,
        ):
            point.co = (*position, 1)
        for object_, position, rotation in zip(
            self._objects, object_positions, object_rotations
        ):
            object_.rotation_euler = tuple(map(math.radians, rotation))
            object_.location = position

        image_paths = {}
        for camera in self._cameras:
            bpy.context.scene.camera = camera
            image_path = output_path / camera.name / f"{image_name}.png"
            bpy.ops.render.render()
            bpy.data.images["Render Result"].save_render(str(image_path))
            image_paths[camera.name] = image_path
        return image_paths
