use crate::engine::EngineHandle;
use crate::renderer::Renderer;
use crate::ui::{hit_test_targets, PointerEvent};
use jni::objects::{JClass, JObject, JString};
use jni::sys::{jboolean, jfloat, jint, jlong};
use jni::JNIEnv;
use std::panic::AssertUnwindSafe;
use std::path::PathBuf;
use std::sync::{Mutex, Once};

pub struct App {
    renderer: Renderer,
    engine: EngineHandle,
}

static INIT: Once = Once::new();

fn app<'a>(h: jlong) -> Option<&'a Mutex<App>> {
    if h == 0 {
        None
    } else {
        Some(unsafe { &*(h as *const Mutex<App>) })
    }
}

fn with<R>(h: jlong, default: R, f: impl FnOnce(&Mutex<App>) -> R) -> R {
    match app(h) {
        Some(m) => match crate::logging::guard_boundary("android_jni", AssertUnwindSafe(|| f(m))) {
            Ok(r) => r,
            Err(err) => {
                log::error!("MonoidEngine JNI boundary error: {err}");
                default
            }
        },
        None => default,
    }
}

#[no_mangle]
pub extern "system" fn Java_com_styx_pbrviz_NativeBridge_nativeInitLogging(
    mut e: JNIEnv,
    _c: JClass,
    log_dir: JString,
) {
    let dir: Option<PathBuf> = e
        .get_string(&log_dir)
        .ok()
        .map(|s| PathBuf::from(String::from(s)));
    let _ = crate::logging::guard_boundary(
        "nativeInitLogging",
        AssertUnwindSafe(move || {
            let cfg = crate::logging::LogConfig {
                level: log::LevelFilter::Info,
                log_dir: dir.clone(),
                ..Default::default()
            };
            match crate::logging::init_logging(cfg) {
                Ok(()) => {
                    crate::logging::install_panic_hook();
                    log::info!("MonoidEngine logging initialized (dir={:?})", dir);
                    crate::logging::flush_logs();
                }
                Err(err) => {
                    let _ = crate::logging::init_logging(crate::logging::LogConfig::default());
                    crate::logging::install_panic_hook();
                    log::error!("Failed to initialize file logging at {:?}: {err}", dir);
                }
            }
        }),
    );
}

#[no_mangle]
pub extern "system" fn Java_com_styx_pbrviz_NativeBridge_nativeCreate(
    _e: JNIEnv,
    _c: JClass,
) -> jlong {
    INIT.call_once(|| {
        let _ = crate::logging::init_logging(crate::logging::LogConfig::default());
        crate::logging::install_panic_hook();
    });
    let a = Box::new(Mutex::new(App {
        renderer: Renderer::new(),
        engine: EngineHandle::start(),
    }));
    Box::into_raw(a) as jlong
}

#[no_mangle]
pub extern "system" fn Java_com_styx_pbrviz_NativeBridge_nativeDestroy(
    _e: JNIEnv,
    _c: JClass,
    h: jlong,
) {
    if h != 0 {
        let _ = crate::logging::guard_boundary(
            "nativeDestroy",
            AssertUnwindSafe(|| unsafe {
                let b = Box::from_raw(h as *mut Mutex<App>);
                b.lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .engine
                    .shutdown();
                drop(b);
            }),
        );
    }
}

#[no_mangle]
pub extern "system" fn Java_com_styx_pbrviz_NativeBridge_nativeSurfaceCreated(
    e: JNIEnv,
    _c: JClass,
    h: jlong,
    surface: JObject,
    w: jint,
    hgt: jint,
) {
    with(h, (), |m| {
        let a = &mut *m.lock().unwrap_or_else(|p| p.into_inner());
        let nw = unsafe {
            ndk_sys::ANativeWindow_fromSurface(
                e.get_native_interface() as *mut _,
                surface.as_raw() as *mut _,
            )
        };
        if nw.is_null() {
            a.renderer.last_error = "ANativeWindow_fromSurface returned null".into();
            log::error!("pbrviz: null native window");
            return;
        }
        match a.renderer.attach(
            nw as *mut std::ffi::c_void,
            w.max(1) as u32,
            hgt.max(1) as u32,
        ) {
            Ok(()) => a.renderer.last_error.clear(),
            Err(err) => {
                log::error!("pbrviz attach failed: {err}");
                a.renderer.last_error = err.to_string();
                unsafe { ndk_sys::ANativeWindow_release(nw) };
            }
        }
    })
}

#[no_mangle]
pub extern "system" fn Java_com_styx_pbrviz_NativeBridge_nativeSurfaceChanged(
    _e: JNIEnv,
    _c: JClass,
    h: jlong,
    w: jint,
    hgt: jint,
) {
    with(h, (), |m| {
        m.lock()
            .unwrap_or_else(|p| p.into_inner())
            .renderer
            .resize(w.max(0) as u32, hgt.max(0) as u32)
    })
}

#[no_mangle]
pub extern "system" fn Java_com_styx_pbrviz_NativeBridge_nativeSurfaceDestroyed(
    _e: JNIEnv,
    _c: JClass,
    h: jlong,
) {
    with(h, (), |m| {
        m.lock()
            .unwrap_or_else(|p| p.into_inner())
            .renderer
            .detach()
    })
}

#[no_mangle]
pub extern "system" fn Java_com_styx_pbrviz_NativeBridge_nativeRender(
    _e: JNIEnv,
    _c: JClass,
    h: jlong,
) {
    with(h, (), |m| {
        let a = &mut *m.lock().unwrap_or_else(|p| p.into_inner());
        let App {
            renderer, engine, ..
        } = a;
        engine.consumer.update();
        renderer.render(engine.consumer.read());
    })
}

#[no_mangle]
pub extern "system" fn Java_com_styx_pbrviz_NativeBridge_nativeOnMoveAxes(
    _e: JNIEnv,
    _c: JClass,
    h: jlong,
    x: jfloat,
    y: jfloat,
) {
    with(h, (), |m| {
        m.lock()
            .unwrap_or_else(|p| p.into_inner())
            .engine
            .input
            .set_move_axes(x, y)
    })
}

#[no_mangle]
pub extern "system" fn Java_com_styx_pbrviz_NativeBridge_nativeOnLookDelta(
    _e: JNIEnv,
    _c: JClass,
    h: jlong,
    yaw: jfloat,
    pitch: jfloat,
) {
    with(h, (), |m| {
        m.lock()
            .unwrap_or_else(|p| p.into_inner())
            .engine
            .input
            .add_look_delta(yaw, pitch)
    })
}

#[no_mangle]
pub extern "system" fn Java_com_styx_pbrviz_NativeBridge_nativeResetPlayer(
    _e: JNIEnv,
    _c: JClass,
    h: jlong,
) {
    with(h, (), |m| {
        m.lock()
            .unwrap_or_else(|p| p.into_inner())
            .engine
            .input
            .request_reset()
    })
}

#[no_mangle]
pub extern "system" fn Java_com_styx_pbrviz_NativeBridge_nativeOnJump(
    _e: JNIEnv,
    _c: JClass,
    h: jlong,
) {
    with(h, (), |m| {
        m.lock()
            .unwrap_or_else(|p| p.into_inner())
            .engine
            .input
            .request_jump()
    })
}

#[no_mangle]
pub extern "system" fn Java_com_styx_pbrviz_NativeBridge_nativeOnCycleMode(
    _e: JNIEnv,
    _c: JClass,
    h: jlong,
) {
    with(h, (), |m| {
        m.lock()
            .unwrap_or_else(|p| p.into_inner())
            .engine
            .input
            .request_cycle_mode()
    })
}

#[no_mangle]
pub extern "system" fn Java_com_styx_pbrviz_NativeBridge_nativeGetLocomotionMode(
    _e: JNIEnv,
    _c: JClass,
    h: jlong,
) -> jint {
    with(h, 0, |m| {
        let a = &mut *m.lock().unwrap_or_else(|p| p.into_inner());
        a.engine.consumer.update();
        a.engine.consumer.read().locomotion_mode as jint
    })
}

#[no_mangle]
pub extern "system" fn Java_com_styx_pbrviz_NativeBridge_nativeSetPaused(
    _e: JNIEnv,
    _c: JClass,
    h: jlong,
    paused: jboolean,
) {
    with(h, (), |m| {
        m.lock()
            .unwrap_or_else(|p| p.into_inner())
            .engine
            .set_paused(paused != 0)
    })
}

#[no_mangle]
pub extern "system" fn Java_com_styx_pbrviz_NativeBridge_nativeGetBackendInfo<'l>(
    e: JNIEnv<'l>,
    _c: JClass<'l>,
    h: jlong,
) -> JString<'l> {
    let txt = with(h, String::from("no renderer"), |m| {
        let a = &mut *m.lock().unwrap_or_else(|p| p.into_inner());
        a.engine.consumer.update();
        let snap = a.engine.consumer.read();
        format!(
            "{}\nECS: {:.0} Hz · {} entities · tid {}\nCam: ({:.1}, {:.1}, {:.1})",
            a.renderer.info(),
            snap.tick_hz,
            snap.entity_count,
            snap.engine_tid,
            snap.camera.pos.x,
            snap.camera.pos.y,
            snap.camera.pos.z
        )
    });
    e.new_string(txt).unwrap_or_default()
}

#[no_mangle]
pub extern "system" fn Java_com_styx_pbrviz_NativeBridge_nativeOnTap(
    _e: JNIEnv,
    _c: JClass,
    h: jlong,
    x: jfloat,
    y: jfloat,
) {
    with(h, (), |m| {
        let a = &*m.lock().unwrap_or_else(|p| p.into_inner());
        let ray = a.renderer.screen_ray(x, y);
        if !a.engine.push_tap(ray) {
            log::warn!("tap queue full");
        }
    })
}

/// Returns true if the touch-down ray hit an interactive world-space UI element (slider/button).
#[no_mangle]
pub extern "system" fn Java_com_styx_pbrviz_NativeBridge_nativeOnPointerDown(
    _e: JNIEnv,
    _c: JClass,
    h: jlong,
    x: jfloat,
    y: jfloat,
) -> jboolean {
    with(h, 0, |m| {
        let a = &mut *m.lock().unwrap_or_else(|p| p.into_inner());
        a.engine.consumer.update();
        let ray = a.renderer.screen_ray(x, y);
        let hit = hit_test_targets(ray, &a.engine.consumer.read().ui_hit_targets);
        if hit {
            a.engine.push_pointer(PointerEvent::Down(ray));
            1
        } else {
            0
        }
    })
}

#[no_mangle]
pub extern "system" fn Java_com_styx_pbrviz_NativeBridge_nativeOnPointerDrag(
    _e: JNIEnv,
    _c: JClass,
    h: jlong,
    x: jfloat,
    y: jfloat,
) {
    with(h, (), |m| {
        let a = &*m.lock().unwrap_or_else(|p| p.into_inner());
        let ray = a.renderer.screen_ray(x, y);
        a.engine.push_pointer(PointerEvent::Drag(ray));
    })
}

#[no_mangle]
pub extern "system" fn Java_com_styx_pbrviz_NativeBridge_nativeOnPointerUp(
    _e: JNIEnv,
    _c: JClass,
    h: jlong,
) {
    with(h, (), |m| {
        let a = &*m.lock().unwrap_or_else(|p| p.into_inner());
        a.engine.push_pointer(PointerEvent::Up);
    })
}

/// Poll for a pending native keyboard edit request triggered by clicking an Inspector field pill.
/// Returns "" when idle (single atomic load), or "idx|gen|comp|field|is_int|label|current_text".
#[no_mangle]
pub extern "system" fn Java_com_styx_pbrviz_NativeBridge_nativePollKeyboardRequest<'l>(
    e: JNIEnv<'l>,
    _c: JClass<'l>,
    h: jlong,
) -> JString<'l> {
    let payload = with(h, String::new(), |m| {
        let a = &*m.lock().unwrap_or_else(|p| p.into_inner());
        match a.engine.poll_keyboard_request() {
            Some(r) => format!(
                "{}|{}|{}|{}|{}|{}|{}",
                r.entity_idx,
                r.entity_gen,
                r.component,
                r.field_idx,
                if r.is_int { 1 } else { 0 },
                r.label,
                r.current_text
            ),
            None => String::new(),
        }
    });
    e.new_string(payload).unwrap_or_default()
}

/// Submit a parsed float or int field edit from the Android keyboard into the lock-free FieldEditQueue.
#[no_mangle]
pub extern "system" fn Java_com_styx_pbrviz_NativeBridge_nativeSubmitFieldEdit(
    _e: JNIEnv,
    _c: JClass,
    h: jlong,
    entity_idx: jint,
    entity_gen: jint,
    component: jint,
    field_idx: jint,
    is_int: jboolean,
    float_val: jfloat,
    int_val: jint,
) {
    with(h, (), |m| {
        let a = &*m.lock().unwrap_or_else(|p| p.into_inner());
        if component >= 0 && component <= u16::MAX as jint {
            let id = crate::inspector::FieldId {
                entity: crate::ecs::Entity {
                    index: entity_idx as u32,
                    generation: entity_gen as u32,
                },
                component: crate::ecs::ComponentId(component as u16),
                field_idx: field_idx as u8,
            };
            let value = if is_int != 0 {
                crate::inspector::FieldValue::Int(int_val)
            } else {
                crate::inspector::FieldValue::Float(float_val)
            };
            a.engine
                .push_field_edit(crate::inspector::FieldEdit { id, value });
        }
    })
}
