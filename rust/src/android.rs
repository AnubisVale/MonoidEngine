use crate::engine::EngineHandle;
use crate::renderer::{PbrState, Renderer};
use jni::objects::{JClass, JObject, JString};
use jni::sys::{jfloat, jint, jlong};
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
        Some(m) => match catch_unwind(AssertUnwindSafe(|| {
            f(m)
        })) {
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
    let a = Box::new(Mutex::new(App { renderer: Renderer::new(), state: PbrState::default(), engine: EngineHandle::start() }));
    Box::into_raw(a) as jlong
}

#[no_mangle]
pub extern "system" fn Java_com_styx_pbrviz_NativeBridge_nativeDestroy(_e: JNIEnv, _c: JClass, h: jlong) {
    if h != 0 {
        let _ = catch_unwind(AssertUnwindSafe(|| unsafe { {
                let b = Box::from_raw(h as *mut Mutex<App>);
                b.lock().unwrap_or_else(|p| p.into_inner()).engine.shutdown();
                drop(b);
            } }));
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
        // ANativeWindow_fromSurface returns an acquired reference; ownership moves to the renderer.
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
        engine.consumer.update(); // lock-free: no clone, no allocation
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

/// Core tweaks only: 2 metallic, 3 roughness, 4 base hue (deg), 10 exposure EV, 11 light azimuth.
#[no_mangle]
pub extern "system" fn Java_com_styx_pbrviz_NativeBridge_nativeSetParam(_e: JNIEnv, _c: JClass, h: jlong, id: jint, v: jfloat) {
    with(h, (), |m| m.lock().unwrap_or_else(|p| p.into_inner()).state.set_param(id, v))
}

#[no_mangle]
pub extern "system" fn Java_com_styx_pbrviz_NativeBridge_nativeGetParam(_e: JNIEnv, _c: JClass, h: jlong, id: jint) -> jfloat {
    with(h, 0.0, |m| m.lock().unwrap_or_else(|p| p.into_inner()).state.get_param(id))
}

#[no_mangle]
pub extern "system" fn Java_com_styx_pbrviz_NativeBridge_nativeSetPaused(_e: JNIEnv, _c: JClass, h: jlong, paused: jni::sys::jboolean) {
    with(h, (), |m| m.lock().unwrap_or_else(|p| p.into_inner()).engine.set_paused(paused != 0))
}

#[no_mangle]
pub extern "system" fn Java_com_styx_pbrviz_NativeBridge_nativeGetBackendInfo<'l>(e: JNIEnv<'l>, _c: JClass<'l>, h: jlong) -> JString<'l> {
    let txt = with(h, String::from("no renderer"), |m| {
        let a = &mut *m.lock().unwrap_or_else(|p| p.into_inner());
        a.engine.consumer.update();
        let snap = a.engine.consumer.read();
        format!(
            "{}\nECS engine: {:.0} Hz · {} entity · tid {} · Shape: {}
Cam: ({:.1}, {:.1}, {:.1})",
            a.renderer.info(), snap.tick_hz, snap.entity_count, snap.engine_tid,
            match snap.instances.first().map(|i| i.morph) { Some(m) if m >= 0.999 => "Diamond", Some(m) if m <= 0.001 => "Cube", Some(_) => "Morphing…", None => "—" },
            snap.camera_pos.x, snap.camera_pos.y, snap.camera_pos.z
        )
    });
    e.new_string(txt).unwrap_or_default()
}

/// Tap on the SurfaceView (surface pixels): unproject with the renderer's current camera and push the
/// world-space ray into the lock-free queue consumed by the ecs-engine thread.
#[no_mangle]
pub extern "system" fn Java_com_styx_pbrviz_NativeBridge_nativeOnTap(_e: JNIEnv, _c: JClass, h: jlong, x: jfloat, y: jfloat) {
    with(h, (), |m| {
        let a = &*m.lock().unwrap_or_else(|p| p.into_inner());
        let ray = a.renderer.screen_ray(x, y);
        if !a.engine.push_tap(ray) { log::warn!("tap queue full"); }
    })
}
