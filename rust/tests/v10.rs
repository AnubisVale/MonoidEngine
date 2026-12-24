use glam::{Quat, Vec3};
use pbrviz::ecs::*;
use pbrviz::engine::{fill_snapshot, spawn_scene, RenderSnapshot};
use pbrviz::inspector::*;
use pbrviz::scene::*;
use pbrviz::ui::*;

fn snap(w: &World) -> RenderSnapshot {
    let mut s = RenderSnapshot::default();
    fill_snapshot(&mut s, w, 120.0, 1, 0);
    s
}
fn fid(e: Entity, c: ComponentKind, i: u8) -> FieldId { FieldId { entity: e, component: c, field_idx: i } }
fn close(a: f32, b: f32) -> bool { (a - b).abs() < 1e-4 }
fn slider_val(w: &World, e: Entity) -> f32 { w.ui_sliders.value[w.ui_sliders.dense_of(e).unwrap()] }

#[test]
fn scene_has_named_skybox_lights_camera_and_per_entity_materials() {
    let mut w = World::default();
    let s = spawn_scene(&mut w);
    assert_eq!(w.names.get(s.skybox), Some("Skybox"));
    assert_eq!(w.names.get(s.key_light), Some("Key Light"));
    assert_eq!(w.names.get(s.fill_light), Some("Fill Light"));
    assert_eq!(w.names.get(s.rim_light), Some("Rim Light"));
    assert!(w.skyboxes.dense_of(s.skybox).is_some());
    assert_eq!(w.lights.len(), 3);
    assert!(w.cameras.dense_of(s.player).is_some());
    assert_eq!(w.cameras.get(s.player).unwrap(), Camera::default());
    assert!(w.materials.dense_of(s.main_cube).is_some() && w.materials.dense_of(s.child_cube).is_some());
    // defaults reproduce the v9 hardcoded values
    let key = w.lights.dense_of(s.key_light).unwrap();
    assert!(close(w.lights.intensity[key], 3.0));
    let _ = Quat::IDENTITY; let kd = w.transforms.dense_of(s.key_light).unwrap();
    let dir = w.transforms.rot[kd] * Vec3::Z;
    assert!((dir - az_el_to_dir(35.0, 40.0)).length() < 1e-4, "{dir:?}");
    let roots = build_visible_hierarchy(&w);
    for e in [s.skybox, s.key_light, s.fill_light, s.rim_light] {
        assert!(roots.iter().any(|r| r.0 == e), "scene entity missing from hierarchy");
    }
}

#[test]
fn light_direction_comes_from_transform_rotation() {
    let mut w = World::default();
    let s = spawn_scene(&mut w);
    // rotate the key light 90 degrees about Y through the Inspector
    assert!(apply_field_edit(&mut w, fid(s.key_light, ComponentKind::Transform, 4), FieldValue::Float(90.0)));
    let sn = snap(&w);
    assert_eq!(sn.light_count, 3);
    let expect = w.transforms.rot[w.transforms.dense_of(s.key_light).unwrap()] * Vec3::Z;
    let got = Vec3::from(sn.lights[0].dir_to_light);
    assert!((got - expect).length() < 1e-4, "{got:?} vs {expect:?}");
    // and the azimuth slider follows the Inspector rotation
    sync_all_sliders_from_material(&mut w);
    assert!(close(slider_val(&w, s.sliders[4]), 90.0), "{}", slider_val(&w, s.sliders[4]));
    // azimuth slider rotates the key light, keeping elevation
    set_editor_param(&mut w, MaterialParam::LightAzimuth, 200.0);
    let sn = snap(&w);
    let (az, el) = dir_to_az_el(Vec3::from(sn.lights[0].dir_to_light));
    assert!(close(az, 200.0) && close(el, 40.0), "{az} {el}");
}

#[test]
fn per_entity_material_is_independent_in_snapshot() {
    let mut w = World::default();
    let s = spawn_scene(&mut w);
    w.inspector.selected_entity = Some(s.child_cube);
    assert!(apply_field_edit(&mut w, fid(s.child_cube, ComponentKind::PbrMaterial, 4), FieldValue::Float(0.1)));
    assert!(apply_field_edit(&mut w, fid(s.child_cube, ComponentKind::PbrMaterial, 9), FieldValue::Float(2.5)));
    let sn = snap(&w);
    assert_eq!(sn.instances.len(), 11);
    let main = sn.instances.iter().find(|i| close(i.material.base_color[3], 1.0)).expect("main cube keeps metallic 1");
    let child = sn.instances.iter().find(|i| close(i.material.base_color[3], 0.1)).expect("child cube metallic 0.1");
    assert!(close(main.material.emissive[0], 0.0));
    assert!(close(child.material.emissive[0], 2.5));
    assert_eq!(w.materials.get(s.main_cube).unwrap(), PbrMaterial::default());
}

#[test]
fn skybox_and_camera_propagate_to_snapshot() {
    let mut w = World::default();
    let s = spawn_scene(&mut w);
    assert!(apply_field_edit(&mut w, fid(s.skybox, ComponentKind::Skybox, 1), FieldValue::Float(0.9)));
    assert!(apply_field_edit(&mut w, fid(s.skybox, ComponentKind::Skybox, 38), FieldValue::Float(0.5)));
    assert!(apply_field_edit(&mut w, fid(s.skybox, ComponentKind::Skybox, 0), FieldValue::Int(0)));
    assert!(apply_field_edit(&mut w, fid(s.player, ComponentKind::Camera, 0), FieldValue::Float(70.0)));
    assert!(apply_field_edit(&mut w, fid(s.player, ComponentKind::Camera, 3), FieldValue::Float(1.8)));
    let sn = snap(&w);
    assert!(close(sn.skybox.zenith[0], 0.9));
    assert!(close(sn.skybox.ibl_intensity, 0.5));
    assert!(!sn.skybox.enabled);
    assert!(close(sn.camera.camera.fov_y_deg, 70.0));
    assert!(close(sn.camera.camera.exposure, 1.8));
    assert_eq!(sn.camera.pos, pbrviz::engine::PLAYER_START);
}

#[test]
fn inspector_reflection_and_clamps_for_new_components() {
    let mut w = World::default();
    let s = spawn_scene(&mut w);
    let kinds = |w: &World, e| inspect_entity(w, e).iter().map(|c| c.kind).collect::<Vec<_>>();
    assert!(kinds(&w, s.main_cube).contains(&ComponentKind::PbrMaterial));
    assert!(kinds(&w, s.key_light).contains(&ComponentKind::DirectionalLight));
    assert!(kinds(&w, s.skybox).contains(&ComponentKind::Skybox));
    assert!(kinds(&w, s.player).contains(&ComponentKind::Camera));
    let sky = inspect_entity(&w, s.skybox).into_iter().find(|c| c.kind == ComponentKind::Skybox).unwrap();
    assert_eq!(sky.fields.len(), 40);

    let m = fid(s.main_cube, ComponentKind::PbrMaterial, 5);
    assert!(apply_field_edit(&mut w, m, FieldValue::Float(7.0)));
    assert!(close(w.materials.get(s.main_cube).unwrap().roughness, 1.0));
    assert!(apply_field_edit(&mut w, fid(s.main_cube, ComponentKind::PbrMaterial, 4), FieldValue::Float(-3.0)));
    assert!(close(w.materials.get(s.main_cube).unwrap().metallic, 0.0));
    assert!(apply_field_edit(&mut w, fid(s.main_cube, ComponentKind::PbrMaterial, 6), FieldValue::Float(4.0)));
    assert!(close(w.materials.get(s.main_cube).unwrap().clearcoat, 1.0));
    assert!(!apply_field_edit(&mut w, m, FieldValue::Float(f32::NAN)));

    let c = s.player;
    assert!(apply_field_edit(&mut w, fid(c, ComponentKind::Camera, 0), FieldValue::Float(5.0)));
    assert!(close(w.cameras.get(c).unwrap().fov_y_deg, 20.0));
    assert!(apply_field_edit(&mut w, fid(c, ComponentKind::Camera, 0), FieldValue::Float(500.0)));
    assert!(close(w.cameras.get(c).unwrap().fov_y_deg, 120.0));
    assert!(apply_field_edit(&mut w, fid(c, ComponentKind::Camera, 1), FieldValue::Float(-1.0)));
    let cam = w.cameras.get(c).unwrap();
    assert!(cam.near > 0.0 && cam.near < cam.far);
    assert!(apply_field_edit(&mut w, fid(c, ComponentKind::Camera, 2), FieldValue::Float(0.0)));
    let cam = w.cameras.get(c).unwrap();
    assert!(cam.far > cam.near);
    assert!(apply_field_edit(&mut w, fid(c, ComponentKind::Camera, 3), FieldValue::Float(-2.0)));
    assert!(close(w.cameras.get(c).unwrap().exposure, 0.0));

    assert!(apply_field_edit(&mut w, fid(s.rim_light, ComponentKind::DirectionalLight, 3), FieldValue::Float(-1.0)));
    assert!(close(w.lights.intensity[w.lights.dense_of(s.rim_light).unwrap()], 0.0));
}

#[test]
fn material_editor_targets_selection_and_stays_in_sync_with_inspector() {
    let mut w = World::default();
    let s = spawn_scene(&mut w);
    let met = s.sliders[0];
    // default target is Main Cube
    assert_eq!(material_editor_target(&w), Some(s.main_cube));
    let pool = pbrviz::scheduler::BatchPool::new();
    let sched = pbrviz::scheduler::Scheduler::engine_default();
    let mut ctx = pbrviz::scheduler::TickContext::new(pool.num_workers());
    w.tick(0.0, &pool, &sched, &mut ctx);
    w.inspector.selected_entity = Some(s.child_cube);
    assert_eq!(material_editor_target(&w), Some(s.child_cube));
    // slider edits the selected child only
    let rd = w.rects.dense_of(met).unwrap();
    let rect = w.rects.local_rect[rd];
    let mid_y = (rect[1] + rect[3]) * 0.5;
    let cd = w.canvases.dense_of(s.canvas).unwrap();
    let td = w.transforms.dense_of(s.canvas).unwrap();
    let wm = w.transforms.world_mat[td];
    let ppu = w.canvases.pixels_per_unit[cd];
    let px = Vec2px(rect[0] + (rect[2] - rect[0]) * 0.3, mid_y);
    let lx = (px.0 - w.canvases.width_px[cd] * 0.5) / ppu;
    let ly = (px.1 - w.canvases.height_px[cd] * 0.5) / ppu;
    let o = wm.transform_point3(glam::Vec3::new(lx, ly, 0.0));
    let n = wm.transform_vector3(glam::Vec3::Z).normalize();
    ui_pointer_system(&[PointerEvent::Down((o + n * 2.0, -n)), PointerEvent::Up], &mut w);
    assert!(close(w.materials.get(s.child_cube).unwrap().metallic, 0.3));
    assert!(close(w.materials.get(s.main_cube).unwrap().metallic, 1.0));

    // Inspector edit of the child's metallic moves the slider
    assert!(apply_field_edit(&mut w, fid(s.child_cube, ComponentKind::PbrMaterial, 4), FieldValue::Float(0.65)));
    assert!(close(slider_val(&w, met), 0.65));
    // Selecting an entity without a material falls back to Main Cube
    w.inspector.selected_entity = Some(s.skybox);
    sync_all_sliders_from_material(&mut w);
    assert_eq!(material_editor_target(&w), Some(s.main_cube));
    assert!(close(slider_val(&w, met), 1.0));

    // Exposure slider <-> Camera exposure
    set_editor_param(&mut w, MaterialParam::Exposure, 2.2);
    assert!(close(w.cameras.get(s.player).unwrap().exposure, 2.2));
    assert!(apply_field_edit(&mut w, fid(s.player, ComponentKind::Camera, 3), FieldValue::Float(0.7)));
    assert!(close(slider_val(&w, s.sliders[3]), 0.7));

    // Preset applies to the target only
    w.inspector.selected_entity = Some(s.child_cube);
    apply_preset_to_target(&mut w, PbrMaterial::matte());
    assert!(close(w.materials.get(s.child_cube).unwrap().metallic, 0.0));
    assert!(close(w.materials.get(s.main_cube).unwrap().metallic, 1.0));
}
#[allow(non_snake_case)]
fn Vec2px(x: f32, y: f32) -> (f32, f32) { (x, y) }

#[test]
fn despawn_removes_new_scene_components() {
    let mut w = World::default();
    let s = spawn_scene(&mut w);
    w.despawn(s.child_cube);
    w.despawn_recursive(s.skybox);
    w.despawn(s.fill_light);
    assert!(w.materials.dense_of(s.child_cube).is_none());
    assert_eq!(w.materials.len(), 10);
    assert!(w.skyboxes.dense_of(s.skybox).is_none());
    assert_eq!(w.lights.len(), 2);
    let sn = snap(&w);
    assert_eq!(sn.light_count, 2);
    assert_eq!(sn.instances.len(), 10);
    assert_eq!(sn.skybox, Skybox::default()); // falls back to defaults when no Skybox exists
    w.despawn(s.player);
    assert!(w.cameras.dense_of(s.player).is_none());
}

#[test]
fn sparse_sets_survive_swap_remove() {
    let mut st = PbrMaterialStore::new();
    let es: Vec<Entity> = (0..5).map(|i| Entity { index: i, generation: 1 }).collect();
    for (i, &e) in es.iter().enumerate() { st.insert(e, PbrMaterial { metallic: i as f32 / 4.0, ..Default::default() }); }
    assert!(st.remove(es[1]));
    assert!(st.remove(es[3]));
    assert!(close(st.get(es[4]).unwrap().metallic, 1.0));
    assert!(close(st.get(es[2]).unwrap().metallic, 0.5));
    assert!(close(st.get(es[0]).unwrap().metallic, 0.0));
    assert!(st.get(es[1]).is_none());
    let mut cs = CameraStore::new();
    cs.insert(es[0], Camera { fov_y_deg: 60.0, ..Default::default() });
    cs.insert(es[1], Camera::default());
    cs.remove(es[0]);
    assert!(close(cs.get(es[1]).unwrap().fov_y_deg, 45.0));
}
