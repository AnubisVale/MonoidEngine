package com.styx.pbrviz;

import android.view.Surface;

public final class NativeBridge {
    static { System.loadLibrary("pbrviz"); }
    private NativeBridge() {}
    public static native void nativeInitLogging(String logDir);
    public static native long nativeCreate();
    public static native void nativeDestroy(long h);
    public static native void nativeSurfaceCreated(long h, Surface s, int w, int hgt);
    public static native void nativeSurfaceChanged(long h, int w, int hgt);
    public static native void nativeSurfaceDestroyed(long h);
    public static native void nativeRender(long h);
    public static native void nativeOnMoveAxes(long h, float x, float y);
    public static native void nativeOnLookDelta(long h, float yawRad, float pitchRad);
    public static native void nativeResetPlayer(long h);
    public static native String nativeGetBackendInfo(long h);
    public static native void nativeOnTap(long h, float x, float y);
    public static native boolean nativeOnPointerDown(long h, float x, float y);
    public static native void nativeOnPointerDrag(long h, float x, float y);
    public static native void nativeOnPointerUp(long h);
    public static native String nativePollKeyboardRequest(long h);
    public static native void nativeSubmitFieldEdit(long h, int entityIdx, int entityGen, int component, int fieldIdx, boolean isInt, float floatVal, int intVal);
    public static native void nativeSetPaused(long h, boolean paused);
    public static native void nativeOnJump(long h);
    public static native void nativeOnCycleMode(long h);
    public static native int nativeGetLocomotionMode(long h);
}
