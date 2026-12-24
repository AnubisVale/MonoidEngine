//! Built-in O(1) World store accessors backed by cached BuiltinIds.

use super::*;

impl World {
    // ------------------------------------------------------------------ Built-in O(1) Store Accessors

    #[inline]
    pub fn transforms(&self) -> &TransformStore {
        self.registry.get_as(self.builtins.transform)
    }
    #[inline]
    pub fn transforms_mut(&mut self) -> &mut TransformStore {
        self.registry.get_as_mut(self.builtins.transform)
    }
    #[inline]
    pub fn spinners(&self) -> &SpinnerStore {
        self.registry.get_as(self.builtins.spinner)
    }
    #[inline]
    pub fn spinners_mut(&mut self) -> &mut SpinnerStore {
        self.registry.get_as_mut(self.builtins.spinner)
    }
    #[inline]
    pub fn buttons(&self) -> &ButtonStore {
        self.registry.get_as(self.builtins.button)
    }
    #[inline]
    pub fn buttons_mut(&mut self) -> &mut ButtonStore {
        self.registry.get_as_mut(self.builtins.button)
    }
    #[inline]
    pub fn inputs(&self) -> &UserInputStore {
        self.registry.get_as(self.builtins.user_input)
    }
    #[inline]
    pub fn inputs_mut(&mut self) -> &mut UserInputStore {
        self.registry.get_as_mut(self.builtins.user_input)
    }
    #[inline]
    pub fn controllers(&self) -> &CharacterControllerStore {
        self.registry.get_as(self.builtins.character_controller)
    }
    #[inline]
    pub fn controllers_mut(&mut self) -> &mut CharacterControllerStore {
        self.registry.get_as_mut(self.builtins.character_controller)
    }
    #[inline]
    pub fn meshes(&self) -> &MeshAssets {
        &self.meshes
    }
    #[inline]
    pub fn meshes_mut(&mut self) -> &mut MeshAssets {
        &mut self.meshes
    }
    #[inline]
    pub fn mesh_renderers(&self) -> &MeshRendererStore {
        self.registry.get_as(self.builtins.mesh_renderer)
    }
    #[inline]
    pub fn mesh_renderers_mut(&mut self) -> &mut MeshRendererStore {
        self.registry.get_as_mut(self.builtins.mesh_renderer)
    }
    #[inline]
    pub fn renderables(&self) -> &MeshRendererStore {
        self.mesh_renderers()
    }
    #[inline]
    pub fn renderables_mut(&mut self) -> &mut MeshRendererStore {
        self.mesh_renderers_mut()
    }
    #[inline]
    pub fn parenting(&self) -> &ParentingStore {
        self.registry.get_as(self.builtins.parenting)
    }
    #[inline]
    pub fn parenting_mut(&mut self) -> &mut ParentingStore {
        self.registry.get_as_mut(self.builtins.parenting)
    }
    #[inline]
    pub fn canvases(&self) -> &CanvasStore {
        self.registry.get_as(self.builtins.canvas)
    }
    #[inline]
    pub fn canvases_mut(&mut self) -> &mut CanvasStore {
        self.registry.get_as_mut(self.builtins.canvas)
    }
    #[inline]
    pub fn rects(&self) -> &RectTransformStore {
        self.registry.get_as(self.builtins.rect_transform)
    }
    #[inline]
    pub fn rects_mut(&mut self) -> &mut RectTransformStore {
        self.registry.get_as_mut(self.builtins.rect_transform)
    }
    #[inline]
    pub fn ui_images(&self) -> &UIImageStore {
        self.registry.get_as(self.builtins.ui_image)
    }
    #[inline]
    pub fn ui_images_mut(&mut self) -> &mut UIImageStore {
        self.registry.get_as_mut(self.builtins.ui_image)
    }
    #[inline]
    pub fn ui_texts(&self) -> &UITextStore {
        self.registry.get_as(self.builtins.ui_text)
    }
    #[inline]
    pub fn ui_texts_mut(&mut self) -> &mut UITextStore {
        self.registry.get_as_mut(self.builtins.ui_text)
    }
    #[inline]
    pub fn ui_sliders(&self) -> &UISliderStore {
        self.registry.get_as(self.builtins.ui_slider)
    }
    #[inline]
    pub fn ui_sliders_mut(&mut self) -> &mut UISliderStore {
        self.registry.get_as_mut(self.builtins.ui_slider)
    }
    #[inline]
    pub fn ui_buttons(&self) -> &UIButtonStore {
        self.registry.get_as(self.builtins.ui_button)
    }
    #[inline]
    pub fn ui_buttons_mut(&mut self) -> &mut UIButtonStore {
        self.registry.get_as_mut(self.builtins.ui_button)
    }
    #[inline]
    pub fn ui_draggables(&self) -> &UIDraggableStore {
        self.registry.get_as(self.builtins.ui_draggable)
    }
    #[inline]
    pub fn ui_draggables_mut(&mut self) -> &mut UIDraggableStore {
        self.registry.get_as_mut(self.builtins.ui_draggable)
    }
    #[inline]
    pub fn ui_scroll_views(&self) -> &UIScrollViewStore {
        self.registry.get_as(self.builtins.ui_scroll_view)
    }
    #[inline]
    pub fn ui_scroll_views_mut(&mut self) -> &mut UIScrollViewStore {
        self.registry.get_as_mut(self.builtins.ui_scroll_view)
    }
    #[inline]
    pub fn names(&self) -> &NameStore {
        self.registry.get_as(self.builtins.name)
    }
    #[inline]
    pub fn names_mut(&mut self) -> &mut NameStore {
        self.registry.get_as_mut(self.builtins.name)
    }
    #[inline]
    pub fn materials(&self) -> &PbrMaterialStore {
        self.registry.get_as(self.builtins.pbr_material)
    }
    #[inline]
    pub fn materials_mut(&mut self) -> &mut PbrMaterialStore {
        self.registry.get_as_mut(self.builtins.pbr_material)
    }
    #[inline]
    pub fn lights(&self) -> &DirectionalLightStore {
        self.registry.get_as(self.builtins.directional_light)
    }
    #[inline]
    pub fn lights_mut(&mut self) -> &mut DirectionalLightStore {
        self.registry.get_as_mut(self.builtins.directional_light)
    }
    pub fn local_lights(&self) -> &LocalLightStore {
        self.registry.get_as(self.builtins.local_light)
    }
    pub fn local_lights_mut(&mut self) -> &mut LocalLightStore {
        self.registry.get_as_mut(self.builtins.local_light)
    }
    #[inline]
    pub fn skyboxes(&self) -> &SkyboxStore {
        self.registry.get_as(self.builtins.skybox)
    }
    #[inline]
    pub fn skyboxes_mut(&mut self) -> &mut SkyboxStore {
        self.registry.get_as_mut(self.builtins.skybox)
    }
    #[inline]
    pub fn cameras(&self) -> &CameraStore {
        self.registry.get_as(self.builtins.camera)
    }
    #[inline]
    pub fn cameras_mut(&mut self) -> &mut CameraStore {
        self.registry.get_as_mut(self.builtins.camera)
    }
    #[inline]
    pub fn gi(&self) -> &GlobalIlluminationStore {
        self.registry.get_as(self.builtins.global_illumination)
    }
    #[inline]
    pub fn gi_mut(&mut self) -> &mut GlobalIlluminationStore {
        self.registry.get_as_mut(self.builtins.global_illumination)
    }
    #[inline]
    pub fn box_colliders(&self) -> &BoxColliderStore {
        self.registry.get_as(self.builtins.box_collider)
    }
    #[inline]
    pub fn box_colliders_mut(&mut self) -> &mut BoxColliderStore {
        self.registry.get_as_mut(self.builtins.box_collider)
    }
    #[inline]
    pub fn sphere_colliders(&self) -> &SphereColliderStore {
        self.registry.get_as(self.builtins.sphere_collider)
    }
    #[inline]
    pub fn sphere_colliders_mut(&mut self) -> &mut SphereColliderStore {
        self.registry.get_as_mut(self.builtins.sphere_collider)
    }
    #[inline]
    pub fn capsule_colliders(&self) -> &CapsuleColliderStore {
        self.registry.get_as(self.builtins.capsule_collider)
    }
    #[inline]
    pub fn capsule_colliders_mut(&mut self) -> &mut CapsuleColliderStore {
        self.registry.get_as_mut(self.builtins.capsule_collider)
    }
    #[inline]
    pub fn locomotions(&self) -> &LocomotionControllerStore {
        self.registry.get_as(self.builtins.locomotion_controller)
    }
    #[inline]
    pub fn locomotions_mut(&mut self) -> &mut LocomotionControllerStore {
        self.registry
            .get_as_mut(self.builtins.locomotion_controller)
    }
}
