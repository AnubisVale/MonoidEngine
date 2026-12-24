//! `World`: entity pool, dynamic `ComponentRegistry`, per-entity `ComponentMask` bitsets,
//! and O(1) cached-ID built-in store accessors.

use glam::Vec2;

use super::entity::{Entity, EntityPool};
use super::hierarchy::{AncestorsIter, ChildrenIter, HierarchyError, ParentingStore};
use super::registry::{ComponentId, ComponentMask, ComponentMaskIter, ComponentRegistry, ErasedStore};
use super::stores::{
    Button, ButtonStore, CharacterController, CharacterControllerStore, MeshRenderer, MeshRendererStore, Spinner,
    SpinnerStore, Transform, TransformStore, UserInputStore,
};
use crate::inspector::{InspectorState, NameStore};
use crate::locomotion::{LocomotionController, LocomotionControllerStore};
use crate::mesh::MeshAssets;
use crate::physics::{
    BoxCollider, BoxColliderStore, CapsuleCollider, CapsuleColliderStore, PhysicsScratch,
    SphereCollider, SphereColliderStore,
};
use crate::scene::{
    Camera, CameraStore, DirectionalLight, DirectionalLightStore, GlobalIllumination,
    GlobalIlluminationStore, PbrMaterial, PbrMaterialStore, Skybox, SkyboxStore,
};
use crate::scheduler::BatchPool;
use crate::ui::{
    Canvas, CanvasStore, RectTransform, RectTransformStore, UIButton, UIButtonStore, UIDraggable,
    UIDraggableStore, UIImage, UIImageStore, UIScrollView, UIScrollViewStore, UISlider,
    UISliderStore, UIText, UITextStore, UiPointerState,
};

/// Cached `ComponentId` handles for all built-in engine stores so inner systems pay O(1)
/// array indexing with zero `HashMap` lookups on hot paths.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BuiltinIds {
    pub transform: ComponentId,
    pub spinner: ComponentId,
    pub button: ComponentId,
    pub user_input: ComponentId,
    pub character_controller: ComponentId,
    pub mesh_renderer: ComponentId,
    pub parenting: ComponentId,
    pub canvas: ComponentId,
    pub rect_transform: ComponentId,
    pub ui_image: ComponentId,
    pub ui_text: ComponentId,
    pub ui_slider: ComponentId,
    pub ui_button: ComponentId,
    pub ui_draggable: ComponentId,
    pub ui_scroll_view: ComponentId,
    pub name: ComponentId,
    pub pbr_material: ComponentId,
    pub directional_light: ComponentId,
    pub skybox: ComponentId,
    pub camera: ComponentId,
    pub global_illumination: ComponentId,
    pub box_collider: ComponentId,
    pub sphere_collider: ComponentId,
    pub capsule_collider: ComponentId,
    pub locomotion_controller: ComponentId,
}

impl BuiltinIds {
    /// Deterministic compile-time IDs matching `World::default()` registration order.
    pub const DEFAULT: Self = Self {
        transform: ComponentId(0),
        spinner: ComponentId(1),
        button: ComponentId(2),
        user_input: ComponentId(3),
        character_controller: ComponentId(4),
        mesh_renderer: ComponentId(5),
        parenting: ComponentId(6),
        canvas: ComponentId(7),
        rect_transform: ComponentId(8),
        ui_image: ComponentId(9),
        ui_text: ComponentId(10),
        ui_slider: ComponentId(11),
        ui_button: ComponentId(12),
        ui_draggable: ComponentId(13),
        ui_scroll_view: ComponentId(14),
        name: ComponentId(15),
        pbr_material: ComponentId(16),
        directional_light: ComponentId(17),
        skybox: ComponentId(18),
        camera: ComponentId(19),
        global_illumination: ComponentId(20),
        box_collider: ComponentId(21),
        sphere_collider: ComponentId(22),
        capsule_collider: ComponentId(23),
        locomotion_controller: ComponentId(24),
    };

    /// Combined mask of all UI stores for scheduler conflict tracking.
    pub const fn ui_mask(self) -> ComponentMask {
        ComponentMask::from_id(self.canvas)
            .union(ComponentMask::from_id(self.rect_transform))
            .union(ComponentMask::from_id(self.ui_image))
            .union(ComponentMask::from_id(self.ui_text))
            .union(ComponentMask::from_id(self.ui_slider))
            .union(ComponentMask::from_id(self.ui_button))
            .union(ComponentMask::from_id(self.ui_draggable))
            .union(ComponentMask::from_id(self.ui_scroll_view))
    }

    /// Combined mask of all collider stores for scheduler conflict tracking.
    pub const fn collider_mask(self) -> ComponentMask {
        ComponentMask::from_id(self.box_collider)
            .union(ComponentMask::from_id(self.sphere_collider))
            .union(ComponentMask::from_id(self.capsule_collider))
    }
}

/// World: owns the entity pool, dynamic `ComponentRegistry`, per-entity presence bitsets,
/// and scene/inspector handles.
pub struct World {
    pub entities: EntityPool,
    pub registry: ComponentRegistry,
    pub builtins: BuiltinIds,
    entity_masks: Vec<ComponentMask>,
    pub meshes: MeshAssets,
    pub physics_scratch: PhysicsScratch,
    pub main_cube: Entity,
    pub key_light: Entity,
    pub skybox: Entity,
    pub gi_entity: Entity,
    pub ui_pointer: UiPointerState,
    pub inspector: InspectorState,
    pub player: Entity,
}

impl Default for World {
    fn default() -> Self {
        let mut registry = ComponentRegistry::new();
        let builtins = BuiltinIds {
            transform: registry.register(TransformStore::default()),
            spinner: registry.register(SpinnerStore::default()),
            button: registry.register(ButtonStore::default()),
            user_input: registry.register(UserInputStore::default()),
            character_controller: registry.register(CharacterControllerStore::default()),
            mesh_renderer: registry.register(MeshRendererStore::default()),
            parenting: registry.register(ParentingStore::default()),
            canvas: registry.register(CanvasStore::default()),
            rect_transform: registry.register(RectTransformStore::default()),
            ui_image: registry.register(UIImageStore::default()),
            ui_text: registry.register(UITextStore::default()),
            ui_slider: registry.register(UISliderStore::default()),
            ui_button: registry.register(UIButtonStore::default()),
            ui_draggable: registry.register(UIDraggableStore::default()),
            ui_scroll_view: registry.register(UIScrollViewStore::default()),
            name: registry.register(NameStore::default()),
            pbr_material: registry.register(PbrMaterialStore::default()),
            directional_light: registry.register(DirectionalLightStore::default()),
            skybox: registry.register(SkyboxStore::default()),
            camera: registry.register(CameraStore::default()),
            global_illumination: registry.register(GlobalIlluminationStore::default()),
            box_collider: registry.register(BoxColliderStore::default()),
            sphere_collider: registry.register(SphereColliderStore::default()),
            capsule_collider: registry.register(CapsuleColliderStore::default()),
            locomotion_controller: registry.register(LocomotionControllerStore::default()),
        };
        debug_assert_eq!(builtins, BuiltinIds::DEFAULT);
        World {
            entities: EntityPool::default(),
            registry,
            builtins,
            entity_masks: Vec::new(),
            meshes: MeshAssets::new(),
            physics_scratch: PhysicsScratch::default(),
            main_cube: Entity::INVALID,
            key_light: Entity::INVALID,
            skybox: Entity::INVALID,
            gi_entity: Entity::INVALID,
            ui_pointer: UiPointerState::default(),
            inspector: InspectorState::default(),
            player: Entity::INVALID,
        }
    }
}

impl World {
    // ------------------------------------------------------------------ Dynamic Registry & Bitset API

    /// Register a new (or plugin) component store and return its `ComponentId`.
    pub fn register_store<S: ErasedStore + 'static>(&mut self, store: S) -> ComponentId {
        self.registry.register(store)
    }

    #[inline]
    pub fn component_id<S: ErasedStore + 'static>(&self) -> Option<ComponentId> {
        self.registry.id_of::<S>()
    }

    #[inline]
    pub fn store<S: ErasedStore + 'static>(&self) -> &S {
        self.registry
            .try_store::<S>()
            .expect("component store not registered in World")
    }

    #[inline]
    pub fn try_store<S: ErasedStore + 'static>(&self) -> Option<&S> {
        self.registry.try_store::<S>()
    }

    #[inline]
    pub fn store_mut<S: ErasedStore + 'static>(&mut self) -> &mut S {
        self.registry
            .try_store_mut::<S>()
            .expect("component store not registered in World")
    }

    #[inline]
    pub fn try_store_mut<S: ErasedStore + 'static>(&mut self) -> Option<&mut S> {
        self.registry.try_store_mut::<S>()
    }

    #[inline]
    pub fn store_by_id(&self, id: ComponentId) -> Option<&dyn ErasedStore> {
        self.registry.get(id)
    }

    #[inline]
    pub fn store_by_id_mut(&mut self, id: ComponentId) -> Option<&mut dyn ErasedStore> {
        self.registry.get_mut(id)
    }

    #[inline]
    pub fn store_by_id_as<S: ErasedStore + 'static>(&self, id: ComponentId) -> &S {
        self.registry.get_as::<S>(id)
    }

    #[inline]
    pub fn store_by_id_as_mut<S: ErasedStore + 'static>(&mut self, id: ComponentId) -> &mut S {
        self.registry.get_as_mut::<S>(id)
    }

    /// Insert or update a component in a registered store `S` on `e`, updating `e`'s presence bitset.
    pub fn insert_component<S: ErasedStore + 'static>(
        &mut self,
        e: Entity,
        f: impl FnOnce(&mut S),
    ) -> bool {
        if !self.entities.is_alive(e) {
            return false;
        }
        let Some(id) = self.registry.id_of::<S>() else {
            return false;
        };
        f(self.registry.get_as_mut::<S>(id));
        self.mark_present(e, id);
        true
    }

    /// Remove a component from registered store `S` on `e`, clearing its bit in `e`'s presence bitset.
    pub fn remove_component<S: ErasedStore + 'static>(&mut self, e: Entity) -> bool {
        let Some(id) = self.registry.id_of::<S>() else {
            return false;
        };
        let removed = self.registry.get_mut(id).is_some_and(|s| s.remove_entity(e));
        if removed {
            self.mark_absent(e, id);
        }
        removed
    }

    #[inline]
    pub fn mark_present(&mut self, e: Entity, id: ComponentId) {
        let idx = e.index as usize;
        if idx >= self.entity_masks.len() {
            self.entity_masks.resize(idx + 1, ComponentMask::EMPTY);
        }
        self.entity_masks[idx].insert(id);
    }

    #[inline]
    pub fn mark_absent(&mut self, e: Entity, id: ComponentId) {
        let idx = e.index as usize;
        if idx < self.entity_masks.len() {
            self.entity_masks[idx].remove(id);
        }
    }

    #[inline]
    pub fn entity_mask(&self, e: Entity) -> ComponentMask {
        if !self.entities.is_alive(e) {
            return ComponentMask::EMPTY;
        }
        self.entity_masks.get(e.index as usize).copied().unwrap_or(ComponentMask::EMPTY)
    }

    #[inline]
    pub fn components_on(&self, e: Entity) -> ComponentMaskIter {
        self.entity_mask(e).iter()
    }

    // ------------------------------------------------------------------ Built-in O(1) Store Accessors

    #[inline] pub fn transforms(&self) -> &TransformStore { self.registry.get_as(self.builtins.transform) }
    #[inline] pub fn transforms_mut(&mut self) -> &mut TransformStore { self.registry.get_as_mut(self.builtins.transform) }
    #[inline] pub fn spinners(&self) -> &SpinnerStore { self.registry.get_as(self.builtins.spinner) }
    #[inline] pub fn spinners_mut(&mut self) -> &mut SpinnerStore { self.registry.get_as_mut(self.builtins.spinner) }
    #[inline] pub fn buttons(&self) -> &ButtonStore { self.registry.get_as(self.builtins.button) }
    #[inline] pub fn buttons_mut(&mut self) -> &mut ButtonStore { self.registry.get_as_mut(self.builtins.button) }
    #[inline] pub fn inputs(&self) -> &UserInputStore { self.registry.get_as(self.builtins.user_input) }
    #[inline] pub fn inputs_mut(&mut self) -> &mut UserInputStore { self.registry.get_as_mut(self.builtins.user_input) }
    #[inline] pub fn controllers(&self) -> &CharacterControllerStore { self.registry.get_as(self.builtins.character_controller) }
    #[inline] pub fn controllers_mut(&mut self) -> &mut CharacterControllerStore { self.registry.get_as_mut(self.builtins.character_controller) }
    #[inline] pub fn meshes(&self) -> &MeshAssets { &self.meshes }
    #[inline] pub fn meshes_mut(&mut self) -> &mut MeshAssets { &mut self.meshes }
    #[inline] pub fn mesh_renderers(&self) -> &MeshRendererStore { self.registry.get_as(self.builtins.mesh_renderer) }
    #[inline] pub fn mesh_renderers_mut(&mut self) -> &mut MeshRendererStore { self.registry.get_as_mut(self.builtins.mesh_renderer) }
    #[inline] pub fn renderables(&self) -> &MeshRendererStore { self.mesh_renderers() }
    #[inline] pub fn renderables_mut(&mut self) -> &mut MeshRendererStore { self.mesh_renderers_mut() }
    #[inline] pub fn parenting(&self) -> &ParentingStore { self.registry.get_as(self.builtins.parenting) }
    #[inline] pub fn parenting_mut(&mut self) -> &mut ParentingStore { self.registry.get_as_mut(self.builtins.parenting) }
    #[inline] pub fn canvases(&self) -> &CanvasStore { self.registry.get_as(self.builtins.canvas) }
    #[inline] pub fn canvases_mut(&mut self) -> &mut CanvasStore { self.registry.get_as_mut(self.builtins.canvas) }
    #[inline] pub fn rects(&self) -> &RectTransformStore { self.registry.get_as(self.builtins.rect_transform) }
    #[inline] pub fn rects_mut(&mut self) -> &mut RectTransformStore { self.registry.get_as_mut(self.builtins.rect_transform) }
    #[inline] pub fn ui_images(&self) -> &UIImageStore { self.registry.get_as(self.builtins.ui_image) }
    #[inline] pub fn ui_images_mut(&mut self) -> &mut UIImageStore { self.registry.get_as_mut(self.builtins.ui_image) }
    #[inline] pub fn ui_texts(&self) -> &UITextStore { self.registry.get_as(self.builtins.ui_text) }
    #[inline] pub fn ui_texts_mut(&mut self) -> &mut UITextStore { self.registry.get_as_mut(self.builtins.ui_text) }
    #[inline] pub fn ui_sliders(&self) -> &UISliderStore { self.registry.get_as(self.builtins.ui_slider) }
    #[inline] pub fn ui_sliders_mut(&mut self) -> &mut UISliderStore { self.registry.get_as_mut(self.builtins.ui_slider) }
    #[inline] pub fn ui_buttons(&self) -> &UIButtonStore { self.registry.get_as(self.builtins.ui_button) }
    #[inline] pub fn ui_buttons_mut(&mut self) -> &mut UIButtonStore { self.registry.get_as_mut(self.builtins.ui_button) }
    #[inline] pub fn ui_draggables(&self) -> &UIDraggableStore { self.registry.get_as(self.builtins.ui_draggable) }
    #[inline] pub fn ui_draggables_mut(&mut self) -> &mut UIDraggableStore { self.registry.get_as_mut(self.builtins.ui_draggable) }
    #[inline] pub fn ui_scroll_views(&self) -> &UIScrollViewStore { self.registry.get_as(self.builtins.ui_scroll_view) }
    #[inline] pub fn ui_scroll_views_mut(&mut self) -> &mut UIScrollViewStore { self.registry.get_as_mut(self.builtins.ui_scroll_view) }
    #[inline] pub fn names(&self) -> &NameStore { self.registry.get_as(self.builtins.name) }
    #[inline] pub fn names_mut(&mut self) -> &mut NameStore { self.registry.get_as_mut(self.builtins.name) }
    #[inline] pub fn materials(&self) -> &PbrMaterialStore { self.registry.get_as(self.builtins.pbr_material) }
    #[inline] pub fn materials_mut(&mut self) -> &mut PbrMaterialStore { self.registry.get_as_mut(self.builtins.pbr_material) }
    #[inline] pub fn lights(&self) -> &DirectionalLightStore { self.registry.get_as(self.builtins.directional_light) }
    #[inline] pub fn lights_mut(&mut self) -> &mut DirectionalLightStore { self.registry.get_as_mut(self.builtins.directional_light) }
    #[inline] pub fn skyboxes(&self) -> &SkyboxStore { self.registry.get_as(self.builtins.skybox) }
    #[inline] pub fn skyboxes_mut(&mut self) -> &mut SkyboxStore { self.registry.get_as_mut(self.builtins.skybox) }
    #[inline] pub fn cameras(&self) -> &CameraStore { self.registry.get_as(self.builtins.camera) }
    #[inline] pub fn cameras_mut(&mut self) -> &mut CameraStore { self.registry.get_as_mut(self.builtins.camera) }
    #[inline] pub fn gi(&self) -> &GlobalIlluminationStore { self.registry.get_as(self.builtins.global_illumination) }
    #[inline] pub fn gi_mut(&mut self) -> &mut GlobalIlluminationStore { self.registry.get_as_mut(self.builtins.global_illumination) }
    #[inline] pub fn box_colliders(&self) -> &BoxColliderStore { self.registry.get_as(self.builtins.box_collider) }
    #[inline] pub fn box_colliders_mut(&mut self) -> &mut BoxColliderStore { self.registry.get_as_mut(self.builtins.box_collider) }
    #[inline] pub fn sphere_colliders(&self) -> &SphereColliderStore { self.registry.get_as(self.builtins.sphere_collider) }
    #[inline] pub fn sphere_colliders_mut(&mut self) -> &mut SphereColliderStore { self.registry.get_as_mut(self.builtins.sphere_collider) }
    #[inline] pub fn capsule_colliders(&self) -> &CapsuleColliderStore { self.registry.get_as(self.builtins.capsule_collider) }
    #[inline] pub fn capsule_colliders_mut(&mut self) -> &mut CapsuleColliderStore { self.registry.get_as_mut(self.builtins.capsule_collider) }
    #[inline] pub fn locomotions(&self) -> &LocomotionControllerStore { self.registry.get_as(self.builtins.locomotion_controller) }
    #[inline] pub fn locomotions_mut(&mut self) -> &mut LocomotionControllerStore { self.registry.get_as_mut(self.builtins.locomotion_controller) }

    // ------------------------------------------------------------------ Lifecycle

    pub fn spawn(&mut self) -> Entity {
        let e = self.entities.spawn();
        let idx = e.index as usize;
        if idx >= self.entity_masks.len() {
            self.entity_masks.resize(idx + 1, ComponentMask::EMPTY);
        } else {
            self.entity_masks[idx] = ComponentMask::EMPTY;
        }
        e
    }

    /// Targeted bitset despawn: only visits the stores whose bits are set in `entity_masks[e.index]`.
    pub fn despawn(&mut self, e: Entity) -> bool {
        if !self.entities.despawn(e) {
            return false;
        }
        let idx = e.index as usize;
        let mask = if idx < self.entity_masks.len() {
            std::mem::replace(&mut self.entity_masks[idx], ComponentMask::EMPTY)
        } else {
            ComponentMask::EMPTY
        };

        let mut had_t = false;
        let mut had_i = false;
        for id in mask.iter() {
            if let Some(store) = self.registry.get_mut(id) {
                let removed = store.remove_entity(e);
                if id == self.builtins.transform {
                    had_t = removed;
                } else if id == self.builtins.user_input {
                    had_i = removed;
                }
            }
        }
        if had_t {
            self.relink_transform_dependents();
        }
        if had_t || had_i {
            self.relink_controllers();
        }
        true
    }

    fn relink_transform_dependents(&mut self) {
        let (t, sp) = self.registry.split_2_mut::<TransformStore, SpinnerStore>(
            self.builtins.transform,
            self.builtins.spinner,
        );
        sp.relink(t);
        let (t, bt) = self.registry.split_2_mut::<TransformStore, ButtonStore>(
            self.builtins.transform,
            self.builtins.button,
        );
        bt.relink(t);

    }

    fn relink_controllers(&mut self) {
        let (t, inp, ctrl) = self.registry.split_3_mut::<
            TransformStore,
            UserInputStore,
            CharacterControllerStore,
        >(
            self.builtins.transform,
            self.builtins.user_input,
            self.builtins.character_controller,
        );
        ctrl.relink(t, inp);
    }

    // ------------------------------------------------------------------ Built-in Insert / Remove Helpers

    pub fn insert_transform(&mut self, e: Entity, t: Transform) {
        if !self.entities.is_alive(e) { return; }
        self.transforms_mut().insert(e, t);
        self.mark_present(e, self.builtins.transform);
        let td = self.transforms().dense_of(e).unwrap() as u32;
        if let Some(d) = self.spinners().dense_of(e) {
            self.spinners_mut().transform_dense[d] = td;
        }
        if let Some(d) = self.buttons().dense_of(e) {
            self.buttons_mut().transform_dense[d] = td;
        }
        self.relink_controllers();

        self.parenting_mut().dirty = true;
    }

    pub fn insert_user_input(&mut self, e: Entity) {
        if !self.entities.is_alive(e) { return; }
        self.inputs_mut().insert(e);
        self.mark_present(e, self.builtins.user_input);
        self.relink_controllers();
    }

    pub fn insert_controller(&mut self, e: Entity, c: CharacterController) {
        if !self.entities.is_alive(e) { return; }
        let (t, inp, ctrl) = self.registry.split_3_mut::<
            TransformStore,
            UserInputStore,
            CharacterControllerStore,
        >(
            self.builtins.transform,
            self.builtins.user_input,
            self.builtins.character_controller,
        );
        ctrl.insert(e, c, t, inp);
        self.mark_present(e, self.builtins.character_controller);
    }

    pub fn insert_mesh_renderer(&mut self, e: Entity, mr: MeshRenderer) {
        if !self.entities.is_alive(e) { return; }
        self.mesh_renderers_mut().insert(e, mr);
        self.mark_present(e, self.builtins.mesh_renderer);
    }

    pub fn insert_renderable(&mut self, e: Entity, mesh_slot: u32) {
        let handle = self
            .meshes
            .handle_for_slot(mesh_slot)
            .unwrap_or(self.meshes.builtins.unit_box);
        self.insert_mesh_renderer(e, MeshRenderer::new(handle));
    }

    pub fn remove_user_input(&mut self, e: Entity) {
        if self.inputs_mut().remove(e) {
            self.mark_absent(e, self.builtins.user_input);
            self.relink_controllers();
        }
    }

    // ---- hierarchy API
    pub fn set_parent(&mut self, child: Entity, parent: Entity) -> Result<(), HierarchyError> {
        let p_id = self.builtins.parenting;
        let res = self.registry.get_as_mut::<ParentingStore>(p_id).set_parent(child, parent, &self.entities);
        if res.is_ok() {
            self.mark_present(child, p_id);
            if !parent.is_null() {
                self.mark_present(parent, p_id);
            }
        }
        res
    }
    pub fn detach_parent(&mut self, child: Entity) -> bool { self.parenting_mut().detach_parent(child) }
    pub fn parent_of(&self, e: Entity) -> Option<Entity> { self.parenting().parent_of(e) }
    pub fn children_of(&self, e: Entity) -> ChildrenIter<'_> { self.parenting().children_of(e) }
    pub fn child_count_of(&self, e: Entity) -> u32 { self.parenting().child_count_of(e) }
    pub fn ancestors_of(&self, e: Entity) -> AncestorsIter<'_> { self.parenting().ancestors_of(e) }
    pub fn descendants_of(&self, e: Entity) -> Vec<Entity> { self.parenting().descendants_of(e) }

    /// Despawn an entity and its whole subtree. Returns the number of entities despawned.
    pub fn despawn_recursive(&mut self, e: Entity) -> usize {
        if !self.entities.is_alive(e) { return 0; }
        let mut all = self.parenting().descendants_of(e);
        all.push(e);
        let mut n = 0;
        for x in all.into_iter().rev() { if self.despawn(x) { n += 1; } }
        n
    }

    /// Remove only the Transform component (marks the propagation order dirty).
    pub fn remove_transform(&mut self, e: Entity) -> bool {
        let r = self.transforms_mut().remove(e);
        if r {
            self.mark_absent(e, self.builtins.transform);
            self.relink_transform_dependents();
            self.relink_controllers();
            self.parenting_mut().dirty = true;
        }
        r
    }

    pub fn insert_name(&mut self, e: Entity, label: impl Into<String>) {
        if !self.entities.is_alive(e) { return; }
        self.names_mut().insert(e, label);
        self.mark_present(e, self.builtins.name);
    }

    pub fn insert_canvas(&mut self, e: Entity, c: Canvas) {
        if !self.entities.is_alive(e) { return; }
        self.canvases_mut().insert(e, c);
        self.mark_present(e, self.builtins.canvas);
        if self.rects().dense_of(e).is_none() {
            self.rects_mut().insert(e, RectTransform {
                anchor_min: Vec2::ZERO, anchor_max: Vec2::ONE, pivot: Vec2::splat(0.5),
                anchored_pos: Vec2::ZERO, size_delta: Vec2::new(c.width_px, c.height_px),
                z_layer: 0.0, clips_children: true,
            });
            self.mark_present(e, self.builtins.rect_transform);
        }
    }

    pub fn insert_rect(&mut self, e: Entity, r: RectTransform) {
        if !self.entities.is_alive(e) { return; }
        self.rects_mut().insert(e, r);
        self.mark_present(e, self.builtins.rect_transform);
    }

    pub fn insert_ui_image(&mut self, e: Entity, img: UIImage) {
        if !self.entities.is_alive(e) { return; }
        self.ui_images_mut().insert(e, img);
        self.mark_present(e, self.builtins.ui_image);
    }

    pub fn insert_ui_text(&mut self, e: Entity, t: UIText) {
        if !self.entities.is_alive(e) { return; }
        self.ui_texts_mut().insert(e, t);
        self.mark_present(e, self.builtins.ui_text);
    }

    pub fn insert_ui_slider(&mut self, e: Entity, s: UISlider) {
        if !self.entities.is_alive(e) { return; }
        self.ui_sliders_mut().insert(e, s);
        self.mark_present(e, self.builtins.ui_slider);
    }

    pub fn insert_ui_button(&mut self, e: Entity, b: UIButton) {
        if !self.entities.is_alive(e) { return; }
        self.ui_buttons_mut().insert(e, b);
        self.mark_present(e, self.builtins.ui_button);
    }

    pub fn insert_ui_draggable(&mut self, e: Entity, d: UIDraggable) {
        if !self.entities.is_alive(e) { return; }
        self.ui_draggables_mut().insert(e, d);
        self.mark_present(e, self.builtins.ui_draggable);
    }

    pub fn insert_ui_scroll_view(&mut self, e: Entity, sv: UIScrollView) {
        if !self.entities.is_alive(e) { return; }
        self.ui_scroll_views_mut().insert(e, sv);
        self.mark_present(e, self.builtins.ui_scroll_view);
    }

    pub fn insert_button(&mut self, e: Entity, b: Button) {
        if !self.entities.is_alive(e) { return; }
        let (t, bt) = self.registry.split_2_mut::<TransformStore, ButtonStore>(
            self.builtins.transform,
            self.builtins.button,
        );
        bt.insert(e, b, t);
        self.mark_present(e, self.builtins.button);
    }

    pub fn insert_spinner(&mut self, e: Entity, s: Spinner) {
        if !self.entities.is_alive(e) { return; }
        let (t, sp) = self.registry.split_2_mut::<TransformStore, SpinnerStore>(
            self.builtins.transform,
            self.builtins.spinner,
        );
        sp.insert(e, s, t);
        self.mark_present(e, self.builtins.spinner);
    }

    pub fn insert_material(&mut self, e: Entity, m: PbrMaterial) {
        if !self.entities.is_alive(e) { return; }
        self.materials_mut().insert(e, m);
        self.mark_present(e, self.builtins.pbr_material);
    }

    pub fn insert_light(&mut self, e: Entity, l: DirectionalLight) {
        if !self.entities.is_alive(e) { return; }
        self.lights_mut().insert(e, l);
        self.mark_present(e, self.builtins.directional_light);
    }

    pub fn insert_skybox(&mut self, e: Entity, s: Skybox) {
        if !self.entities.is_alive(e) { return; }
        self.skyboxes_mut().insert(e, s);
        self.mark_present(e, self.builtins.skybox);
    }

    pub fn insert_camera(&mut self, e: Entity, c: Camera) {
        if !self.entities.is_alive(e) { return; }
        self.cameras_mut().insert(e, c);
        self.mark_present(e, self.builtins.camera);
    }

    pub fn insert_gi(&mut self, e: Entity, g: GlobalIllumination) {
        if !self.entities.is_alive(e) { return; }
        self.gi_mut().insert(e, g);
        self.mark_present(e, self.builtins.global_illumination);
    }

    pub fn insert_box_collider(&mut self, e: Entity, c: BoxCollider) {
        if !self.entities.is_alive(e) { return; }
        self.box_colliders_mut().insert(e, c);
        self.mark_present(e, self.builtins.box_collider);
    }

    pub fn insert_sphere_collider(&mut self, e: Entity, c: SphereCollider) {
        if !self.entities.is_alive(e) { return; }
        self.sphere_colliders_mut().insert(e, c);
        self.mark_present(e, self.builtins.sphere_collider);
    }

    pub fn insert_capsule_collider(&mut self, e: Entity, c: CapsuleCollider) {
        if !self.entities.is_alive(e) { return; }
        self.capsule_colliders_mut().insert(e, c);
        self.mark_present(e, self.builtins.capsule_collider);
    }

    pub fn insert_locomotion(&mut self, e: Entity, l: LocomotionController) {
        if !self.entities.is_alive(e) { return; }
        self.locomotions_mut().insert(e, l);
        self.mark_present(e, self.builtins.locomotion_controller);
    }

    /// Run one simulation tick through the scheduler on the given persistent pool.
    pub fn tick(
        &mut self,
        dt: f32,
        pool: &BatchPool,
        sched: &crate::scheduler::Scheduler,
        ctx: &mut crate::scheduler::TickContext,
    ) {
        ctx.dt = dt;
        sched.run_tick(self, pool, ctx);
    }

    /// Typed fallible wrapper around set_parent returning EcsError.
    pub fn try_set_parent(&mut self, child: Entity, parent: Entity) -> Result<(), crate::error::EcsError> {
        if !self.entities.is_alive(child) {
            return Err(crate::error::EcsError::DeadEntity(child));
        }
        if !parent.is_null() && !self.entities.is_alive(parent) {
            return Err(crate::error::EcsError::DeadEntity(parent));
        }
        if child == parent {
            return Err(crate::error::EcsError::SelfParent(child));
        }
        self.set_parent(child, parent).map_err(|he| match he {
            HierarchyError::DeadEntity => crate::error::EcsError::DeadEntity(child),
            HierarchyError::SelfParent => crate::error::EcsError::SelfParent(child),
            HierarchyError::Cycle => crate::error::EcsError::ParentCycle { child, parent },
        })?;
        Ok(())
    }

    /// Typed fallible transform lookup returning EcsError.
    pub fn try_get_transform(&self, e: Entity) -> Result<Transform, crate::error::EcsError> {
        if !self.entities.is_alive(e) {
            return Err(crate::error::EcsError::DeadEntity(e));
        }
        self.transforms().get(e).ok_or(crate::error::EcsError::MissingComponent {
            entity: e,
            component: "Transform",
        })
    }

    /// Typed fallible despawn returning EcsError::DeadEntity if already dead.
    pub fn try_despawn(&mut self, e: Entity) -> Result<(), crate::error::EcsError> {
        if !self.entities.is_alive(e) {
            return Err(crate::error::EcsError::DeadEntity(e));
        }
        self.despawn(e);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{Quat, Vec3, Vec3A};
    use crate::error::EcsError;
    use crate::scheduler::{BatchPool, Scheduler, TickContext};

    #[test]
    fn entity_lifecycle_generation_recycling_and_typed_errors() {
        let mut w = World::default();
        let e1 = w.spawn();
        let e2 = w.spawn();
        assert!(w.entities.is_alive(e1));
        assert_eq!(w.try_get_transform(e1).unwrap_err(), EcsError::MissingComponent { entity: e1, component: "Transform" });

        w.insert_transform(e1, Transform { pos: Vec3A::new(1.0, 2.0, 3.0), ..Default::default() });
        w.insert_transform(e2, Transform { pos: Vec3A::new(4.0, 0.0, 0.0), ..Default::default() });
        assert_eq!(w.try_get_transform(e1).unwrap().pos, Vec3A::new(1.0, 2.0, 3.0));

        assert_eq!(w.try_set_parent(e1, e1), Err(EcsError::SelfParent(e1)));
        w.try_set_parent(e2, e1).expect("e2 under e1");
        assert_eq!(w.try_set_parent(e1, e2), Err(EcsError::ParentCycle { child: e1, parent: e2 }));
        w.parenting().check_invariants().expect("valid tree");

        let kids: Vec<Entity> = w.parenting().children_of(e1).collect();
        assert_eq!(kids, vec![e2]);
        let ancs: Vec<Entity> = w.parenting().ancestors_of(e2).collect();
        assert!(ancs.contains(&e1));

        w.try_despawn(e1).expect("despawn e1");
        assert!(!w.entities.is_alive(e1));
        assert!(w.entities.is_alive(e2));
        w.try_despawn(e2).expect("despawn e2");
        assert!(!w.entities.is_alive(e2));
        assert_eq!(w.try_despawn(e1), Err(EcsError::DeadEntity(e1)));
        assert_eq!(w.try_get_transform(e1).unwrap_err(), EcsError::DeadEntity(e1));

        let e3 = w.spawn();
        assert_ne!(e3, e1);
        assert!(w.entities.is_alive(e3));
    }

    #[test]
    fn spinner_button_controller_and_world_tick() {
        let mut w = World::default();
        let root = w.spawn();
        w.insert_transform(root, Transform::default());
        w.insert_spinner(root, Spinner { axis: Vec3A::Y, speed: 1.5 });
        w.insert_button(root, Button::default());
        w.insert_renderable(root, 0);

        let child = w.spawn();
        w.insert_transform(child, Transform { pos: Vec3A::new(1.0, 0.0, 0.0), ..Default::default() });
        w.insert_renderable(child, 0);
        w.try_set_parent(child, root).unwrap();

        let player = w.spawn();
        w.insert_transform(player, Transform { pos: Vec3A::new(0.0, 1.0, 4.0), ..Default::default() });
        w.insert_user_input(player);
        w.insert_controller(player, CharacterController::default());
        w.player = player;

        let mut pool = BatchPool::new();
        let sched = Scheduler::engine_default();
        let mut ctx = TickContext::new(pool.num_workers());

        if let Some(bd) = w.buttons().dense_of(root) { w.buttons_mut().toggled[bd] = 1; }
        let d = w.inputs().dense_of(player).unwrap();
        w.inputs_mut().look_delta[d] = glam::Vec2::new(0.2, 0.1);
        w.inputs_mut().move_axes[d] = glam::Vec2::new(0.5, 0.5);
        for _ in 0..20 {
            w.tick(1.0 / 60.0, &pool, &sched, &mut ctx);
        }
        assert!(w.buttons().morph_for_transform_entity(root.index) > 0.0);
        assert!(w.transforms().get(root).unwrap().rot != Quat::IDENTITY);

        assert!(w.remove_transform(child));
        assert!(!w.remove_transform(child));
        pool.shutdown();
    }

    #[test]
    fn reparent_despawn_recursive_and_store_removals() {
        let mut w = World::default();
        let a = w.spawn();
        let b = w.spawn();
        let c = w.spawn();
        w.insert_transform(a, Transform { pos: Vec3A::new(2.0, 0.0, 0.0), ..Default::default() });
        w.insert_transform(b, Transform { pos: Vec3A::new(3.0, 1.0, 0.0), ..Default::default() });
        w.insert_transform(c, Transform { pos: Vec3A::new(1.0, 0.0, 0.0), ..Default::default() });
        w.insert_spinner(b, Spinner { axis: Vec3A::Y, speed: 1.0 });
        w.insert_button(b, Button::default());
        w.insert_renderable(b, 0);
        w.insert_user_input(b);
        w.insert_controller(b, CharacterController::default());

        w.try_set_parent(b, a).expect("parent b under a");
        w.try_set_parent(c, b).expect("parent c under b");

        let mut pool = BatchPool::new();
        let sched = Scheduler::engine_default();
        let mut ctx = TickContext::new(pool.num_workers());
        w.tick(1.0 / 60.0, &pool, &sched, &mut ctx);
        let bd = w.transforms().dense_of(b).unwrap();
        let world_b = w.transforms().world_mat[bd].w_axis.truncate();
        assert!((world_b - Vec3::new(5.0, 1.0, 0.0)).length() < 1e-2);

        // Remove individual components from stores
        assert!(w.spinners_mut().remove(b));
        assert!(w.buttons_mut().remove(b));
        assert!(w.renderables_mut().remove(b));
        assert!(w.controllers_mut().remove(b));
        assert!(w.inputs_mut().remove(b));

        // Despawn recursive cascades to entire subtree a -> b -> c
        assert_eq!(w.despawn_recursive(a), 3);
        assert!(!w.entities.is_alive(a));
        assert!(!w.entities.is_alive(b));
        assert!(!w.entities.is_alive(c));
        pool.shutdown();
    }

    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    pub struct PluginPulse {
        rate: f32,
        enabled: bool,
        ticks: i32,
    }

    crate::define_soa_store!(
        PluginPulseStore,
        PluginPulse,
        {
            rate: f32,
            enabled: bool,
            ticks: i32,
        },
        reflect("PluginPulse") {
            "rate": crate::ecs::FieldKind::Float { min: 0.0, max: 60.0 } =>
                get(|s, d| crate::ecs::FieldValue::Float(s.rate[d])),
                set(|s, d, v| { s.rate[d] = v.as_f32().clamp(0.0, 60.0); }),
            "enabled": crate::ecs::FieldKind::Bool =>
                get(|s, d| crate::ecs::FieldValue::Int(i32::from(s.enabled[d]))),
                set(|s, d, v| { s.enabled[d] = v.as_i32() != 0; }),
            "ticks": readonly(crate::ecs::FieldKind::Int { min: 0, max: i32::MAX }) =>
                get(|s, d| crate::ecs::FieldValue::Int(s.ticks[d])),
        }
    );

    #[test]
    fn runtime_plugin_store_reflection_scheduler_and_bitset_despawn() {
        use crate::ecs::{ComponentId, ComponentMask, FieldValue};
        use crate::inspector::{apply_field_edit, inspect_entity, read_field_value, try_apply_field_edit, FieldId};
        use crate::scheduler::{BatchPool, Scheduler, SystemAccess, SystemId, TickContext};

        // Multi-word ComponentMask coverage across both u64 words
        let high_id = ComponentId(95);
        let mut mask = ComponentMask::from_ids(&[ComponentId(3), high_id]);
        assert_eq!(mask.count(), 2);
        assert!(mask.contains(ComponentId(3)));
        assert!(mask.contains(high_id));
        let collected: Vec<ComponentId> = mask.iter().collect();
        assert_eq!(collected, vec![ComponentId(3), high_id]);
        mask.remove(high_id);
        assert!(!mask.contains(high_id));
        assert_eq!((mask & ComponentMask::from_id(ComponentId(3))).count(), 1);

        // Register custom runtime plugin store on World
        let mut w = World::default();
        let pid = w.register_store(PluginPulseStore::new());
        assert_eq!(w.register_store(PluginPulseStore::new()), pid); // idempotent
        assert_eq!(w.component_id::<PluginPulseStore>(), Some(pid));

        let e = w.spawn();
        w.insert_transform(e, Transform::default());
        assert!(w.insert_component::<PluginPulseStore>(e, |s| {
            s.insert(e, PluginPulse { rate: 2.0, enabled: true, ticks: 0 });
        }));
        assert!(w.entity_mask(e).contains(pid));
        assert_eq!(w.store::<PluginPulseStore>().get(e).unwrap().rate, 2.0);

        // Generic Inspector discovers and reflects the plugin store with zero changes to inspector/
        let comps = inspect_entity(&w, e);
        let pulse_comp = comps.iter().find(|c| c.component == pid).expect("plugin component inspected");
        assert_eq!(pulse_comp.name, "PluginPulse");
        assert_eq!(pulse_comp.fields.len(), 3);
        assert_eq!(pulse_comp.fields[0].name, "rate");
        assert_eq!(pulse_comp.fields[0].value, FieldValue::Float(2.0));
        assert!(!pulse_comp.fields[2].editable);

        // Edit via generic FieldId
        assert!(apply_field_edit(&mut w, FieldId { entity: e, component: pid, field_idx: 0 }, FieldValue::Float(12.5)));
        assert_eq!(read_field_value(&w, FieldId { entity: e, component: pid, field_idx: 0 }), Some(FieldValue::Float(12.5)));
        // Read-only field returns EcsError::ReadOnlyField
        assert!(matches!(
            try_apply_field_edit(&mut w, FieldId { entity: e, component: pid, field_idx: 2 }, FieldValue::Int(99)),
            Err(crate::error::EcsError::ReadOnlyField { component: "PluginPulse", field: "ticks" })
        ));

        // Schedule a custom plugin system keyed by pid's ComponentMask
        let pmask = ComponentMask::from_id(pid);
        let sched = Scheduler::build(vec![
            (SystemId::Custom(42), "plugin_pulse", SystemAccess::new(ComponentMask::TRANSFORM, pmask)),
            (SystemId::TransformMatrix, "transform_matrix", SystemAccess::new(ComponentMask::TRANSFORM | ComponentMask::PARENTING, ComponentMask::TRANSFORM)),
        ]).expect("plugin DAG valid");
        let pool = BatchPool::new();
        let mut ctx = TickContext::new(pool.num_workers());
        sched.run_tick_with(&mut w, &pool, &mut ctx, &mut |sys_id, world, _, _| {
            if sys_id == 42 {
                let s = world.store_by_id_as_mut::<PluginPulseStore>(pid);
                for t in &mut s.ticks {
                    *t += 1;
                }
            }
        });
        assert_eq!(read_field_value(&w, FieldId { entity: e, component: pid, field_idx: 2 }), Some(FieldValue::Int(1)));

        // Targeted bitset despawn cleans up the plugin store automatically
        assert!(w.despawn(e));
        assert!(w.store::<PluginPulseStore>().is_empty());
        assert!(w.entity_mask(e).is_empty());
    }
}
