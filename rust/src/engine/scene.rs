//! Default scene construction (spawn_scene) and the SceneEntities handles it returns.

use super::*;

/// Scene entities created by `spawn_scene`.
#[derive(Clone, Debug)]
pub struct SceneEntities {
    pub main_cube: Entity,
    pub child_cube: Entity,
    pub floor: Entity,
    pub test_objects: [Entity; 8],
    pub parkour_blocks: Vec<Entity>,
    pub parkour_beacon: Entity,
    pub showcase_meshes: [Entity; 4],
    pub cornell_box: Entity,
    pub cornell_box_parts: [Entity; 8],
    pub player: Entity,
    pub inspector_canvas: Entity,
    pub skybox: Entity,
    pub gi: Entity,
    pub key_light: Entity,
    pub fill_light: Entity,
    pub rim_light: Entity,
    pub local_lights: Vec<Entity>,
}

/// Default scene: spinning showcase button cube + child, 100x100m pure-Box floor, 8 PBR test cubes,
/// a 20-block Minecraft-style pure-cube parkour course with an emissive summit beacon, a procedural
/// mesh showcase (Cylinder, Sphere, Capsule, Quad), lighting, and the in-world Inspector.
pub fn spawn_scene(world: &mut World) -> SceneEntities {
    use crate::ecs::{Button, CharacterController, Spinner, Transform};
    use crate::locomotion::LocomotionController;
    use crate::physics::{BoxCollider, CapsuleCollider, SphereCollider};

    let builtins = world.meshes.builtins;

    // Spinning showcase cube (ChamferCube 3D morph button).
    let cube = world.spawn();
    world.insert_name(cube, "Main Cube");
    world.insert_transform(cube, Transform::default());
    world.insert_spinner(
        cube,
        Spinner {
            axis: Vec3A::new(0.35, 1.0, 0.22).normalize(),
            speed: 1.1,
        },
    );
    world.insert_button(cube, Button::default());
    world.insert_mesh_renderer(cube, MeshRenderer::new(builtins.chamfer_cube));
    world.insert_material(cube, PbrMaterial::default());
    world.insert_box_collider(cube, BoxCollider::for_cube_mesh());
    world.main_cube = cube;

    // Orbiting child cube parented to Main Cube.
    let child = world.spawn();
    world.insert_name(child, "Child Cube");
    world.insert_transform(
        child,
        Transform {
            pos: Vec3A::new(1.65, 0.0, 0.0),
            scale: Vec3A::splat(0.42),
            ..Default::default()
        },
    );
    world.insert_spinner(
        child,
        Spinner {
            axis: Vec3A::new(-0.2, 1.0, 0.5).normalize(),
            speed: 2.4,
        },
    );
    world.insert_button(
        child,
        Button {
            hit_radius: 1.0,
            ..Default::default()
        },
    );
    world.insert_mesh_renderer(child, MeshRenderer::new(builtins.chamfer_cube));
    world.insert_material(child, PbrMaterial::default());
    world.insert_box_collider(child, BoxCollider::for_cube_mesh());
    world
        .set_parent(child, cube)
        .expect("child cube parents to main cube");

    // 100m x 100m physical PBR floor slab using pure Box procedural mesh (exact 1:1 mesh-to-collider match).
    let floor = world.spawn();
    world.insert_name(floor, "Floor");
    world.insert_transform(
        floor,
        Transform {
            pos: Vec3A::new(0.0, FLOOR_TOP_Y - FLOOR_THICKNESS_M * 0.5, 0.0),
            rot: Quat::IDENTITY,
            scale: Vec3A::new(FLOOR_SIZE_M, FLOOR_THICKNESS_M, FLOOR_SIZE_M),
        },
    );
    world.insert_mesh_renderer(floor, MeshRenderer::new(builtins.unit_box));
    world.insert_box_collider(floor, BoxCollider::default());
    world.insert_material(
        floor,
        PbrMaterial {
            base_color: [0.38, 0.40, 0.44].map(srgb_to_linear),
            hue: 220.0,
            metallic: 0.08,
            roughness: 0.32,
            clearcoat: 0.15,
            clearcoat_roughness: 0.20,
            ior: 1.5,
            ..Default::default()
        },
    );

    // 8 diverse PBR & emissive pure-Box test cubes resting flush on the 100x100m Floor.
    let spawn_prop = |world: &mut World, name: &str, pos: Vec3, yaw: f32, mat: PbrMaterial| {
        let e = world.spawn();
        world.insert_name(e, name);
        world.insert_transform(
            e,
            Transform {
                pos: pos.into(),
                rot: Quat::from_rotation_y(yaw),
                scale: Vec3A::splat(PROP_SCALE),
            },
        );
        world.insert_button(
            e,
            Button {
                hit_radius: 0.9,
                ..Default::default()
            },
        );
        world.insert_mesh_renderer(e, MeshRenderer::new(builtins.unit_box));
        world.insert_box_collider(e, BoxCollider::default());
        world.insert_material(e, mat);
        e
    };
    let test_objects = [
        spawn_prop(
            world,
            "Mirror Chrome",
            Vec3::new(-2.10, PROP_CENTER_Y, -1.60),
            0.35,
            PbrMaterial {
                base_color: [0.95, 0.96, 0.98].map(srgb_to_linear),
                hue: 210.0,
                metallic: 1.0,
                roughness: 0.05,
                ..Default::default()
            },
        ),
        spawn_prop(
            world,
            "Brushed Copper",
            Vec3::new(-0.75, PROP_CENTER_Y, -2.25),
            -0.25,
            PbrMaterial {
                base_color: [0.92, 0.48, 0.34].map(srgb_to_linear),
                hue: 14.0,
                metallic: 1.0,
                roughness: 0.28,
                anisotropy: 0.78,
                anisotropy_rotation: 30.0,
                ..Default::default()
            },
        ),
        spawn_prop(
            world,
            "Rough Gunmetal",
            Vec3::new(0.75, PROP_CENTER_Y, -2.25),
            0.40,
            PbrMaterial {
                base_color: [0.38, 0.40, 0.44].map(srgb_to_linear),
                hue: 220.0,
                metallic: 0.95,
                roughness: 0.62,
                ..Default::default()
            },
        ),
        spawn_prop(
            world,
            "Clearcoat Ruby",
            Vec3::new(2.10, PROP_CENTER_Y, -1.60),
            -0.35,
            PbrMaterial {
                base_color: [0.78, 0.06, 0.08].map(srgb_to_linear),
                hue: 358.0,
                metallic: 0.0,
                roughness: 0.42,
                clearcoat: 1.0,
                clearcoat_roughness: 0.06,
                clearcoat_ior: 1.65,
                subsurface: 0.35,
                subsurface_color: [0.95, 0.12, 0.08],
                ..Default::default()
            },
        ),
        spawn_prop(
            world,
            "Matte Ceramic",
            Vec3::new(-1.40, PROP_CENTER_Y, 1.75),
            0.20,
            PbrMaterial {
                base_color: [0.85, 0.78, 0.68].map(srgb_to_linear),
                hue: 35.0,
                metallic: 0.0,
                roughness: 0.88,
                ..Default::default()
            },
        ),
        spawn_prop(
            world,
            "Emissive Beacon",
            Vec3::new(0.45, PROP_CENTER_Y, 1.90),
            -0.20,
            PbrMaterial {
                base_color: [0.12, 0.75, 0.95].map(srgb_to_linear),
                hue: 194.0,
                metallic: 0.0,
                roughness: 0.35,
                emissive: [0.35, 3.2, 4.5],
                ..Default::default()
            },
        ),
        spawn_prop(
            world,
            "Iridescent Titanium",
            Vec3::new(-2.60, PROP_CENTER_Y, 0.15),
            0.45,
            PbrMaterial {
                base_color: [0.74, 0.76, 0.80].map(srgb_to_linear),
                hue: 215.0,
                metallic: 0.95,
                roughness: 0.18,
                iridescence: 1.0,
                iridescence_ior: 1.6,
                iridescence_thickness_nm: 420.0,
                ..Default::default()
            },
        ),
        spawn_prop(
            world,
            "Velvet Plum",
            Vec3::new(1.95, PROP_CENTER_Y, 1.95),
            -0.45,
            PbrMaterial {
                base_color: [0.22, 0.06, 0.28],
                hue: 290.0,
                metallic: 0.0,
                roughness: 0.85,
                sheen_color: [0.95, 0.55, 0.90],
                sheen_roughness: 0.35,
                ..Default::default()
            },
        ),
    ];

    // ---- Minecraft-style Pure-Cube Parkour Course (pure Box meshes, exact BoxColliders, zero morphing) ----
    let mat_stone = PbrMaterial {
        base_color: [0.58, 0.60, 0.63].map(srgb_to_linear),
        hue: 215.0,
        metallic: 0.0,
        roughness: 0.82,
        ..Default::default()
    };
    let mat_emerald = PbrMaterial {
        base_color: [0.14, 0.72, 0.54].map(srgb_to_linear),
        hue: 160.0,
        metallic: 0.05,
        roughness: 0.34,
        clearcoat: 0.5,
        clearcoat_roughness: 0.14,
        emissive: [0.05, 0.65, 0.45],
        ..Default::default()
    };
    let mat_copper = PbrMaterial {
        base_color: [0.88, 0.46, 0.30].map(srgb_to_linear),
        hue: 16.0,
        metallic: 0.92,
        roughness: 0.30,
        ..Default::default()
    };
    let mat_checkpoint_cyan = PbrMaterial {
        base_color: [0.12, 0.76, 0.94].map(srgb_to_linear),
        hue: 194.0,
        metallic: 0.05,
        roughness: 0.30,
        clearcoat: 0.6,
        clearcoat_roughness: 0.12,
        emissive: [0.10, 0.85, 1.25],
        ..Default::default()
    };
    let mat_slate = PbrMaterial {
        base_color: [0.22, 0.25, 0.32].map(srgb_to_linear),
        hue: 222.0,
        metallic: 0.15,
        roughness: 0.65,
        ..Default::default()
    };
    let mat_gold = PbrMaterial {
        base_color: [0.96, 0.76, 0.28].map(srgb_to_linear),
        hue: 43.0,
        metallic: 0.98,
        roughness: 0.20,
        ..Default::default()
    };
    let mat_beacon = PbrMaterial {
        base_color: [0.98, 0.88, 0.42].map(srgb_to_linear),
        hue: 48.0,
        metallic: 0.2,
        roughness: 0.18,
        clearcoat: 0.8,
        clearcoat_roughness: 0.08,
        emissive: [3.2, 2.8, 1.6],
        ..Default::default()
    };

    let spawn_parkour_block = |world: &mut World,
                               name: &str,
                               x: f32,
                               z: f32,
                               top_above_floor: f32,
                               scale: Vec3,
                               mat: PbrMaterial| {
        let center_y = FLOOR_TOP_Y + top_above_floor - scale.y * 0.5;
        let e = world.spawn();
        world.insert_name(e, name);
        world.insert_transform(
            e,
            Transform {
                pos: Vec3A::new(x, center_y, z),
                rot: Quat::IDENTITY,
                scale: scale.into(),
            },
        );
        world.insert_mesh_renderer(e, MeshRenderer::new(builtins.unit_box));
        world.insert_box_collider(e, BoxCollider::default());
        world.insert_material(e, mat);
        e
    };

    let parkour_specs: &[(&str, f32, f32, f32, Vec3, PbrMaterial)] = &[
        // Section 1: Entry & 1/2/3-block Minecraft warmup heading -Z
        (
            "Parkour Step 0",
            0.0,
            -4.5,
            0.50,
            Vec3::new(2.0, 0.5, 2.0),
            mat_stone,
        ),
        (
            "Parkour Start",
            0.0,
            -7.0,
            1.00,
            Vec3::new(3.0, 1.0, 3.0),
            mat_stone,
        ),
        (
            "Parkour 1-Block",
            0.0,
            -10.5,
            1.50,
            Vec3::new(2.0, 1.0, 2.0),
            mat_stone,
        ),
        (
            "Parkour 2-Block",
            0.0,
            -14.5,
            2.00,
            Vec3::new(2.0, 1.0, 2.0),
            mat_stone,
        ),
        (
            "Parkour 3-Block",
            0.0,
            -19.5,
            2.00,
            Vec3::new(2.0, 1.0, 2.0),
            mat_stone,
        ),
        (
            "Parkour Checkpoint 1",
            0.0,
            -23.5,
            2.50,
            Vec3::new(3.0, 1.0, 3.0),
            mat_emerald,
        ),
        // Section 2: Stepping-stone pillars zigzagging toward -X
        (
            "Parkour Pillar 1",
            -4.0,
            -24.5,
            3.00,
            Vec3::new(1.5, 3.0, 1.5),
            mat_copper,
        ),
        (
            "Parkour Pillar 2",
            -7.5,
            -22.5,
            3.70,
            Vec3::new(1.5, 3.7, 1.5),
            mat_copper,
        ),
        (
            "Parkour Pillar 3",
            -11.0,
            -24.5,
            4.40,
            Vec3::new(1.5, 4.4, 1.5),
            mat_copper,
        ),
        (
            "Parkour Checkpoint 2",
            -14.5,
            -23.5,
            5.00,
            Vec3::new(3.0, 1.0, 3.0),
            mat_checkpoint_cyan,
        ),
        // Section 3: Narrow 1x1m ledges heading +Z
        (
            "Parkour Ledge 1",
            -14.5,
            -19.5,
            5.50,
            Vec3::new(1.0, 1.0, 1.0),
            mat_slate,
        ),
        (
            "Parkour Ledge 2",
            -14.5,
            -16.5,
            6.00,
            Vec3::new(1.0, 1.0, 1.0),
            mat_slate,
        ),
        (
            "Parkour Ledge 3",
            -14.5,
            -13.5,
            6.50,
            Vec3::new(1.0, 1.0, 1.0),
            mat_slate,
        ),
        (
            "Parkour Ledge 4",
            -14.5,
            -10.0,
            7.00,
            Vec3::new(1.0, 1.0, 2.0),
            mat_slate,
        ),
        // Section 4: Ascending spiral tower
        (
            "Parkour Spiral 1",
            -11.5,
            -8.5,
            7.75,
            Vec3::new(2.0, 1.0, 2.0),
            mat_gold,
        ),
        (
            "Parkour Spiral 2",
            -9.0,
            -11.0,
            8.50,
            Vec3::new(2.0, 1.0, 2.0),
            mat_emerald,
        ),
        (
            "Parkour Spiral 3",
            -11.5,
            -13.5,
            9.25,
            Vec3::new(2.0, 1.0, 2.0),
            mat_gold,
        ),
        (
            "Parkour Spiral 4",
            -14.0,
            -11.0,
            10.00,
            Vec3::new(2.0, 1.0, 2.0),
            mat_emerald,
        ),
        // Section 5: Summit platform
        (
            "Parkour Summit",
            -11.0,
            -7.5,
            10.75,
            Vec3::new(4.0, 1.0, 4.0),
            mat_gold,
        ),
    ];

    let mut parkour_blocks = Vec::with_capacity(parkour_specs.len());
    for &(name, x, z, top_y, scale, mat) in parkour_specs {
        parkour_blocks.push(spawn_parkour_block(world, name, x, z, top_y, scale, mat));
    }
    let parkour_beacon = spawn_parkour_block(
        world,
        "Parkour Beacon",
        -11.0,
        -7.5,
        11.75,
        Vec3::splat(1.0),
        mat_beacon,
    );

    // ---- Procedural Mesh Showcase (Cylinder, Sphere, Capsule, Quad) off to +X ----
    let show_cyl = world.spawn();
    world.insert_name(show_cyl, "Showcase Cylinder");
    world.insert_transform(
        show_cyl,
        Transform {
            pos: Vec3A::new(8.0, FLOOR_TOP_Y + 0.60, -4.0),
            rot: Quat::IDENTITY,
            scale: Vec3A::splat(1.2),
        },
    );
    world.insert_mesh_renderer(show_cyl, MeshRenderer::new(builtins.cylinder));
    world.insert_box_collider(show_cyl, BoxCollider::default());
    world.insert_material(show_cyl, mat_gold);

    let show_sph = world.spawn();
    world.insert_name(show_sph, "Showcase Sphere");
    world.insert_transform(
        show_sph,
        Transform {
            pos: Vec3A::new(8.0, FLOOR_TOP_Y + 0.60, -1.5),
            rot: Quat::IDENTITY,
            scale: Vec3A::splat(1.2),
        },
    );
    world.insert_mesh_renderer(show_sph, MeshRenderer::new(builtins.sphere));
    world.insert_sphere_collider(
        show_sph,
        SphereCollider {
            radius: 0.5,
            ..Default::default()
        },
    );
    world.insert_material(
        show_sph,
        PbrMaterial {
            base_color: [0.22, 0.52, 0.96].map(srgb_to_linear),
            hue: 215.0,
            metallic: 0.85,
            roughness: 0.14,
            clearcoat: 0.7,
            clearcoat_roughness: 0.08,
            ..Default::default()
        },
    );

    let show_cap = world.spawn();
    world.insert_name(show_cap, "Showcase Capsule");
    world.insert_transform(
        show_cap,
        Transform {
            pos: Vec3A::new(8.0, FLOOR_TOP_Y + 0.80, 1.0),
            rot: Quat::IDENTITY,
            scale: Vec3A::ONE,
        },
    );
    world.insert_mesh_renderer(show_cap, MeshRenderer::new(builtins.capsule));
    world.insert_capsule_collider(
        show_cap,
        CapsuleCollider {
            radius: 0.35,
            half_height: 0.45,
            ..Default::default()
        },
    );
    world.insert_material(show_cap, mat_emerald);

    let show_quad = world.spawn();
    world.insert_name(show_quad, "Showcase Quad");
    world.insert_transform(
        show_quad,
        Transform {
            pos: Vec3A::new(8.0, FLOOR_TOP_Y + 0.02, 3.5),
            rot: Quat::IDENTITY,
            scale: Vec3A::new(2.0, 1.0, 2.0),
        },
    );
    world.insert_mesh_renderer(show_quad, MeshRenderer::new(builtins.quad));
    world.insert_box_collider(
        show_quad,
        BoxCollider {
            half_extents: [0.5, 0.02, 0.5],
            ..Default::default()
        },
    );
    world.insert_material(show_quad, mat_checkpoint_cyan);

    let showcase_meshes = [show_cyl, show_sph, show_cap, show_quad];

    // ---- Cornell-Inspired VXGI Test Box (pure Box meshes, exact BoxColliders, strictly inside [-6, +6]^3 VXGI volume) ----
    // Positioned at (-3.9, FLOOR_TOP_Y, +3.9), open on +X facing the player spawn so you can walk straight inside.
    let cornell_root = world.spawn();
    world.insert_name(cornell_root, "Cornell Box");
    world.insert_transform(
        cornell_root,
        Transform {
            pos: Vec3A::new(-3.9, FLOOR_TOP_Y, 3.9),
            rot: Quat::IDENTITY,
            scale: Vec3A::ONE,
        },
    );

    let mat_cornell_white = PbrMaterial {
        base_color: [0.84, 0.83, 0.80].map(srgb_to_linear),
        hue: 40.0,
        metallic: 0.0,
        roughness: 0.92,
        ..Default::default()
    };
    let mat_cornell_red = PbrMaterial {
        base_color: [0.78, 0.08, 0.06].map(srgb_to_linear),
        hue: 2.0,
        metallic: 0.0,
        roughness: 0.92,
        ..Default::default()
    };
    let mat_cornell_green = PbrMaterial {
        base_color: [0.08, 0.68, 0.12].map(srgb_to_linear),
        hue: 124.0,
        metallic: 0.0,
        roughness: 0.92,
        ..Default::default()
    };
    let mat_cornell_light = PbrMaterial {
        base_color: [1.0, 0.96, 0.88].map(srgb_to_linear),
        hue: 40.0,
        metallic: 0.0,
        roughness: 0.90,
        emissive: [7.5, 6.8, 5.4],
        ..Default::default()
    };

    let spawn_cornell_part =
        |world: &mut World, name: &str, pos: Vec3, yaw: f32, scale: Vec3, mat: PbrMaterial| {
            let e = world.spawn();
            world.insert_name(e, name);
            world.insert_transform(
                e,
                Transform {
                    pos: pos.into(),
                    rot: Quat::from_rotation_y(yaw),
                    scale: scale.into(),
                },
            );
            world.insert_mesh_renderer(e, MeshRenderer::new(builtins.unit_box));
            world.insert_box_collider(e, BoxCollider::default());
            world.insert_material(e, mat);
            world
                .set_parent(e, cornell_root)
                .expect("cornell part parents to Cornell Box");
            e
        };

    let cornell_box_parts = [
        spawn_cornell_part(
            world,
            "Cornell Floor",
            Vec3::new(0.00, 0.04, 0.00),
            0.00,
            Vec3::new(4.00, 0.08, 4.00),
            mat_cornell_white,
        ),
        spawn_cornell_part(
            world,
            "Cornell Ceiling",
            Vec3::new(0.00, 3.52, 0.00),
            0.00,
            Vec3::new(4.00, 0.16, 4.00),
            mat_cornell_white,
        ),
        spawn_cornell_part(
            world,
            "Cornell Back Wall",
            Vec3::new(-1.92, 1.76, 0.00),
            0.00,
            Vec3::new(0.16, 3.36, 4.00),
            mat_cornell_white,
        ),
        spawn_cornell_part(
            world,
            "Cornell Left Wall",
            Vec3::new(0.00, 1.76, 1.92),
            0.00,
            Vec3::new(4.00, 3.36, 0.16),
            mat_cornell_red,
        ),
        spawn_cornell_part(
            world,
            "Cornell Right Wall",
            Vec3::new(0.00, 1.76, -1.92),
            0.00,
            Vec3::new(4.00, 3.36, 0.16),
            mat_cornell_green,
        ),
        spawn_cornell_part(
            world,
            "Cornell Ceiling Light",
            Vec3::new(0.00, 3.40, 0.00),
            0.00,
            Vec3::new(1.30, 0.08, 1.30),
            mat_cornell_light,
        ),
        spawn_cornell_part(
            world,
            "Cornell Tall Cube",
            Vec3::new(-0.55, 1.03, 0.60),
            0.32,
            Vec3::new(0.95, 1.90, 0.95),
            mat_cornell_white,
        ),
        spawn_cornell_part(
            world,
            "Cornell Short Cube",
            Vec3::new(0.45, 0.58, -0.55),
            -0.38,
            Vec3::new(1.00, 1.00, 1.00),
            mat_cornell_white,
        ),
    ];

    // Player camera entity: eye height at Transform.pos.y, capsule feet 1.30 m below eye.
    let player = world.spawn();
    world.insert_name(player, "Player");
    world.insert_transform(
        player,
        Transform {
            pos: PLAYER_START.into(),
            ..Default::default()
        },
    );
    world.insert_user_input(player);
    world.insert_controller(player, CharacterController::default());
    world.insert_locomotion(player, LocomotionController::default());
    world.insert_capsule_collider(
        player,
        CapsuleCollider {
            center: [0.0, -0.55, 0.0],
            radius: 0.30,
            half_height: 0.45,
            ..Default::default()
        },
    );
    world.insert_camera(player, Camera::default());
    world.player = player;

    // Skybox: procedural studio environment (background + PBR image-based lighting).
    let skybox = world.spawn();
    world.insert_name(skybox, "Skybox");
    world.insert_transform(skybox, Transform::default());
    world.insert_skybox(skybox, Skybox::default());
    world.skybox = skybox;

    // Global Illumination: 4-part hybrid diffuse + specular GI settings.
    let gi = world.spawn();
    world.insert_name(gi, "Global Illumination");
    world.insert_transform(gi, Transform::default());
    world.insert_gi(gi, GlobalIllumination::default());
    world.gi_entity = gi;

    // Directional lights. Direction TO the light = the entity's local +Z axis.
    let spawn_light =
        |world: &mut World, name: &str, dir: Vec3, color: [f32; 3], intensity: f32| {
            let e = world.spawn();
            world.insert_name(e, name);
            world.insert_transform(
                e,
                Transform {
                    rot: crate::scene::rotation_facing(dir),
                    ..Default::default()
                },
            );
            world.insert_light(e, DirectionalLight { color, intensity });
            e
        };
    let key_light = spawn_light(
        world,
        "Key Light",
        crate::scene::az_el_to_dir(
            crate::ui::KEY_LIGHT_AZIMUTH_DEG,
            crate::ui::KEY_LIGHT_ELEVATION_DEG,
        ),
        crate::ui::kelvin_to_rgb(crate::ui::KEY_LIGHT_KELVIN),
        3.0,
    );
    world.key_light = key_light;
    let fill_light = spawn_light(
        world,
        "Fill Light",
        Vec3::new(-0.5217025, 0.4155714, -0.7450684),
        [0.55, 0.65, 0.85],
        0.35,
    );
    let rim_light = spawn_light(
        world,
        "Rim Light",
        Vec3::new(-0.4277464, -0.0416542, -0.9029385),
        [0.8, 0.85, 1.0],
        0.6,
    );

    // Physical local lights (2.5D Tiled Forward+): warm/cool parkour accents & showcase spotlight.
    // Positioned well outside the Cornell Box so the Cornell Box remains 100% physically accurate.
    let mut local_lights = Vec::new();
    let spawn_local = |world: &mut World, name: &str, pos: Vec3, dir: Vec3, light: LocalLight| {
        let e = world.spawn();
        world.insert_name(e, name);
        world.insert_transform(
            e,
            Transform {
                pos: pos.into(),
                rot: crate::scene::rotation_facing(dir),
                ..Default::default()
            },
        );
        world.insert_local_light(e, light);
        e
    };
    local_lights.push(spawn_local(
        world,
        "Parkour Amber Lamp",
        Vec3::new(0.0, 2.6, 5.5),
        Vec3::NEG_Y,
        LocalLight {
            color: [1.0, 0.72, 0.38],
            intensity: 18.0,
            range: 11.0,
            is_spot: false,
            ..Default::default()
        },
    ));
    local_lights.push(spawn_local(
        world,
        "Parkour Cyan Accent",
        Vec3::new(6.0, 4.2, 14.0),
        Vec3::NEG_Y,
        LocalLight {
            color: [0.35, 0.85, 1.0],
            intensity: 24.0,
            range: 14.0,
            is_spot: false,
            ..Default::default()
        },
    ));
    local_lights.push(spawn_local(
        world,
        "Showcase Spotlight",
        Vec3::new(-4.5, 4.6, 1.5),
        Vec3::new(0.0, -1.0, -0.15).normalize(),
        LocalLight {
            color: [1.0, 0.94, 0.84],
            intensity: 38.0,
            range: 14.0,
            is_spot: true,
            inner_cone_deg: 22.0,
            outer_cone_deg: 38.0,
            enabled: true,
        },
    ));
    local_lights.push(spawn_local(
        world,
        "Goal Beacon Light",
        Vec3::new(0.0, 8.8, 28.0),
        Vec3::NEG_Y,
        LocalLight {
            color: [1.0, 0.86, 0.45],
            intensity: 32.0,
            range: 18.0,
            is_spot: false,
            ..Default::default()
        },
    ));

    let inspector_canvas = spawn_inspector_canvas(world, cube);
    // Warm the cached MeshTableSnapshot so the very first frame pays zero vertex copying.
    let _ = world.meshes.snapshot();

    SceneEntities {
        main_cube: cube,
        child_cube: child,
        floor,
        test_objects,
        parkour_blocks,
        parkour_beacon,
        showcase_meshes,
        cornell_box: cornell_root,
        cornell_box_parts,
        player,
        inspector_canvas,
        skybox,
        gi,
        key_light,
        fill_light,
        rim_light,
        local_lights,
    }
}
