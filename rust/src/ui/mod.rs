//! In-world physical PBR + emission UI system (sparse-set SoA, Parenting-driven, depth-parallel).

pub mod material_editor;
pub mod pointer;
pub mod stores;
pub mod systems;

pub use material_editor::{
    active_camera_entity, apply_preset_to_target, default_key_light, default_key_light_rotation,
    format_param_value, get_editor_param, kelvin_to_rgb, material_editor_target, reset_editor,
    set_editor_param, MaterialParam, KEY_LIGHT_AZIMUTH_DEG, KEY_LIGHT_ELEVATION_DEG,
    KEY_LIGHT_KELVIN,
};
pub use pointer::{
    hit_test_targets, pointer_queue, ray_to_canvas_px, rect_contains, rect_intersect,
    PointerConsumer, PointerEvent, PointerProducer, UiHitTarget, UiInstance,
};
pub use stores::{
    Canvas, CanvasStore, RectTransform, RectTransformStore, TextAlign, UIButton, UIButtonAction,
    UIButtonStore, UIDraggable, UIDraggableStore, UIImage, UIImageStore, UIScrollView,
    UIScrollViewStore, UISlider, UISliderStore, UIText, UITextStore,
};
pub use systems::{
    collect_ui_instances, sync_all_sliders_from_material, sync_slider_visuals, ui_layout_system,
    ui_pointer_system, ui_scroll_inertia_system, UiPointerState, UI_DEPTH_Z_STEP,
    UI_DRAG_THRESHOLD_PX,
};

pub use crate::scene::srgb_to_linear;
