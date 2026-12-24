use crate::engine::EngineHandle;
use crate::renderer::{PbrState, Renderer};
use crate::ui::{hit_test_targets, PointerEvent};
use jni::objects::{JClass, JObject, JString};
use jni::sys::{jboolean, jfloat, jint, jlong};
use jni::JNIEnv;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Mutex, Once};

pub struct App {
    renderer: Renderer,
    state: PbrState,
    engine: EngineHandle,
}

static INIT: Once = Once::new();

fn app<'a>(h: jlong) -> Option<&'a Mutex<App>> {
    if h == 0 { None } else { Some(unsafe { &*(h as *const Mutex<App>) }) }
}

fn with<R>(h: jlong, default: R, f: impl FnOnce(&Mutex<App>) -> R) -> R {
    match app(h) {
        Some(m) => match catch_unwind(AssertUnwindSafe(|| f(m))) {
            Ok(r) => r,
            Err(_) => { log::error!("pbrviz: caught panic in native call"); default }
        },
        None => default,
    }
}

#[no_mangle]
pub extern "system" fn Java_com_styx_pbrviz_NativeBridge_nativeCreate(_e: JNIEnv, _c: JClass) -> jlong {
    INIT.call_once(|| {
        android_logger::init_once(android_logger::Config::default().with_max_level(log::LevelFilter::Info).with_tag("pbrviz"));
        std::panic::set_hook(Box::new(|info| log::error!("pbrviz panic: {info}")));
    });
    let a = Box::new(Mutex::new(App {
        renderer: Renderer::new(),
        state: PbrState::default(),
        engine: EngineHandle::start(),
    }));
    Box::into_raw(a) as jlong
}

#[no_mangle]
pub extern "system" fn Java_com_styx_pbrviz_NativeBridge_nativeDestroy(_e: JNIEnv, _c: JClass, h: jlong) {
    if h != 0 {
        let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
            let b = Box::from_raw(h as *mut Mutex<App>);
            b.lock().unwrap_or_else(|p| p.into_inner()).engine.shutdown();
            drop(b);
        }));
    }
}

#[no_mangle]
pub extern "system" fn Java_com_styx_pbrviz_NativeBridge_nativeSurfaceCreated(e: JNIEnv, _c: JClass, h: jlong, surface: JObject, w: jint, hgt: jint) {
    with(h, (), |m| {
        let a = &mut *m.lock().unwrap_or_else(|p| p.into_inner());
        let nw = unsafe { ndk_sys::ANativeWindow_fromSurface(e.get_native_interface() as *mut _, surface.as_raw() as *mut _) };
        if nw.is_null() {
            a.renderer.last_error = "ANativeWindow_fromSurface returned null".into();
            log::error!("pbrviz: null native window");
            return;
        }
        match a.renderer.attach(nw as *mut std::ffi::c_void, w.max(1) as u32, hgt.max(1) as u32) {
            Ok(()) => a.renderer.last_error.clear(),
            Err(err) => {
                log::error!("pbrviz attach failed: {err}");
                a.renderer.last_error = err;
                unsafe { ndk_sys::ANativeWindow_release(nw) };
            }
        }
    })
}

#[no_mangle]
pub extern "system" fn Java_com_styx_pbrviz_NativeBridge_nativeSurfaceChanged(_e: JNIEnv, _c: JClass, h: jlong, w: jint, hgt: jint) {
    with(h, (), |m| m.lock().unwrap_or_else(|p| p.into_inner()).renderer.resize(w.max(0) as u32, hgt.max(0) as u32))
}

#[no_mangle]
pub extern "system" fn Java_com_styx_pbrviz_NativeBridge_nativeSurfaceDestroyed(_e: JNIEnv, _c: JClass, h: jlong) {
    with(h, (), |m| m.lock().unwrap_or_else(|p| p.into_inner()).renderer.detach())
}

#[no_mangle]
pub extern "system" fn Java_com_styx_pbrviz_NativeBridge_nativeRender(_e: JNIEnv, _c: JClass, h: jlong) {
    with(h, (), |m| {
        let a = &mut *m.lock().unwrap_or_else(|p| p.into_inner());
        let App { renderer, state, engine } = a;
        engine.consumer.update();
        renderer.render(state, engine.consumer.read());
    })
}

#[no_mangle]
pub extern "system" fn Java_com_styx_pbrviz_NativeBridge_nativeOnMoveAxes(_e: JNIEnv, _c: JClass, h: jlong, x: jfloat, y: jfloat) {
    with(h, (), |m| m.lock().unwrap_or_else(|p| p.into_inner()).engine.input.set_move_axes(x, y))
}

#[no_mangle]
pub extern "system" fn Java_com_styx_pbrviz_NativeBridge_nativeOnLookDelta(_e: JNIEnv, _c: JClass, h: jlong, yaw: jfloat, pitch: jfloat) {
    with(h, (), |m| m.lock().unwrap_or_else(|p| p.into_inner()).engine.input.add_look_delta(yaw, pitch))
}

#[no_mangle]
pub extern "system" fn Java_com_styx_pbrviz_NativeBridge_nativeResetPlayer(_e: JNIEnv, _c: JClass, h: jlong) {
    with(h, (), |m| m.lock().unwrap_or_else(|p| p.into_inner()).engine.input.request_reset())
}

#[no_mangle]
pub extern "system" fn Java_com_styx_pbrviz_NativeBridge_nativeSetPaused(_e: JNIEnv, _c: JClass, h: jlong, paused: jboolean) {
    with(h, (), |m| m.lock().unwrap_or_else(|p| p.into_inner()).engine.set_paused(paused != 0))
}

#[no_mangle]
pub extern "system" fn Java_com_styx_pbrviz_NativeBridge_nativeGetBackendInfo<'l>(e: JNIEnv<'l>, _c: JClass<'l>, h: jlong) -> JString<'l> {
    let txt = with(h, String::from("no renderer"), |m| {
        let a = &mut *m.lock().unwrap_or_else(|p| p.into_inner());
        a.engine.consumer.update();
        let snap = a.engine.consumer.read();
        format!(
            "{}\nECS: {:.0} Hz · {} entities · tid {}\nCam: ({:.1}, {:.1}, {:.1})",
            a.renderer.info(), snap.tick_hz, snap.entity_count, snap.engine_tid,
            snap.camera_pos.x, snap.camera_pos.y, snap.camera_pos.z
        )
    });
    e.new_string(txt).unwrap_or_default()
}

#[no_mangle]
pub extern "system" fn Java_com_styx_pbrviz_NativeBridge_nativeOnTap(_e: JNIEnv, _c: JClass, h: jlong, x: jfloat, y: jfloat) {
    with(h, (), |m| {
        let a = &*m.lock().unwrap_or_else(|p| p.into_inner());
        let ray = a.renderer.screen_ray(x, y);
        if !a.engine.push_tap(ray) { log::warn!("tap queue full"); }
    })
}

/// Returns true if the touch-down ray hit an interactive world-space UI element (slider/button).
#[no_mangle]
pub extern "system" fn Java_com_styx_pbrviz_NativeBridge_nativeOnPointerDown(_e: JNIEnv, _c: JClass, h: jlong, x: jfloat, y: jfloat) -> jboolean {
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
pub extern "system" fn Java_com_styx_pbrviz_NativeBridge_nativeOnPointerDrag(_e: JNIEnv, _c: JClass, h: jlong, x: jfloat, y: jfloat) {
    with(h, (), |m| {
        let a = &*m.lock().unwrap_or_else(|p| p.into_inner());
        let ray = a.renderer.screen_ray(x, y);
        a.engine.push_pointer(PointerEvent::Drag(ray));
    })
}

#[no_mangle]
pub extern "system" fn Java_com_styx_pbrviz_NativeBridge_nativeOnPointerUp(_e: JNIEnv, _c: JClass, h: jlong) {
    with(h, (), |m| {
        let a = &*m.lock().unwrap_or_else(|p| p.into_inner());
        a.engine.push_pointer(PointerEvent::Up);
    })
}
