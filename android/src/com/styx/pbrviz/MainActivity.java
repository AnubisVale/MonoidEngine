package com.styx.pbrviz;

import android.app.Activity;
import android.os.Bundle;
import android.os.Handler;
import android.os.HandlerThread;
import android.view.Choreographer;
import android.view.GestureDetector;
import android.view.Gravity;
import android.view.MotionEvent;
import android.view.SurfaceHolder;
import android.view.SurfaceView;
import android.view.View;
import android.view.WindowManager;
import android.widget.FrameLayout;
import android.widget.TextView;

public class MainActivity extends Activity implements SurfaceHolder.Callback, Choreographer.FrameCallback {
    long handle;
    SurfaceView surfaceView;
    ControlsView controls;
    TextView hud;
    HandlerThread renderThread;
    Handler renderHandler;
    volatile boolean surfaceReady = false;
    volatile boolean resumed = false;
    volatile boolean framePosted = false;
    final Runnable frameRunnable = new Runnable() {
        @Override public void run() {
            if (surfaceReady && handle != 0) NativeBridge.nativeRender(handle);
        }
    };

    @Override protected void onCreate(Bundle b) {
        super.onCreate(b);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        handle = NativeBridge.nativeCreate();
        renderThread = new HandlerThread("pbrviz-render");
        renderThread.start();
        renderHandler = new Handler(renderThread.getLooper());

        FrameLayout root = new FrameLayout(this);
        root.setBackgroundColor(0xFF000000);
        surfaceView = new SurfaceView(this);
        surfaceView.getHolder().addCallback(this);
        root.addView(surfaceView, new FrameLayout.LayoutParams(-1, -1));

        controls = new ControlsView(this, handle);
        FrameLayout.LayoutParams cp = new FrameLayout.LayoutParams(-1, -2, Gravity.BOTTOM);
        root.addView(controls, cp);

        hud = new TextView(this);
        hud.setTextColor(0xFFE8EEF7);
        hud.setTextSize(12);
        hud.setBackground(ControlsView.roundRect(0xB0141820, dp(18)));
        hud.setPadding(dp(14), dp(7), dp(14), dp(7));
        hud.setText("starting…");
        FrameLayout.LayoutParams hp = new FrameLayout.LayoutParams(-2, -2, Gravity.TOP | Gravity.START);
        hp.setMargins(dp(12), dp(36), 0, 0);
        root.addView(hud, hp);

        final TextView toggle = new TextView(this);
        toggle.setText("☰ PBR");
        toggle.setTextColor(0xFFE8EEF7);
        toggle.setTextSize(12);
        toggle.setBackground(ControlsView.roundRect(0xB0141820, dp(18)));
        toggle.setPadding(dp(14), dp(7), dp(14), dp(7));
        FrameLayout.LayoutParams tp = new FrameLayout.LayoutParams(-2, -2, Gravity.TOP | Gravity.END);
        tp.setMargins(0, dp(36), dp(12), 0);
        root.addView(toggle, tp);
        toggle.setOnClickListener(new View.OnClickListener() {
            @Override public void onClick(View v) {
                boolean show = controls.getVisibility() != View.VISIBLE;
                controls.setVisibility(show ? View.VISIBLE : View.GONE);
                toggle.setText(show ? "☰ PBR" : "☰ Show");
            }
        });

        JoystickView joystick = new JoystickView(this, new JoystickView.Listener() {
            @Override public void onAxes(float x, float y) { if (handle != 0) NativeBridge.nativeOnMoveAxes(handle, x, y); }
        });
        FrameLayout.LayoutParams jp = new FrameLayout.LayoutParams(dp(130), dp(130), Gravity.BOTTOM | Gravity.START);
        // sit above the collapsible controls drawer (max 46% of screen height)
        jp.setMargins(dp(20), 0, 0, (int) (getResources().getDisplayMetrics().heightPixels * 0.46f) + dp(16));
        root.addView(joystick, jp);

        setContentView(root);
        hideSystemUi();
        setupTouch();
    }

    int dp(float v) { return (int) (v * getResources().getDisplayMetrics().density + 0.5f); }

    void hideSystemUi() {
        getWindow().getDecorView().setSystemUiVisibility(
            View.SYSTEM_UI_FLAG_IMMERSIVE_STICKY | View.SYSTEM_UI_FLAG_FULLSCREEN
            | View.SYSTEM_UI_FLAG_HIDE_NAVIGATION | View.SYSTEM_UI_FLAG_LAYOUT_STABLE
            | View.SYSTEM_UI_FLAG_LAYOUT_FULLSCREEN | View.SYSTEM_UI_FLAG_LAYOUT_HIDE_NAVIGATION);
    }
    @Override public void onWindowFocusChanged(boolean f) { super.onWindowFocusChanged(f); if (f) hideSystemUi(); }

    void setupTouch() {
        final GestureDetector gd = new GestureDetector(this, new GestureDetector.SimpleOnGestureListener() {
            @Override public boolean onDoubleTap(MotionEvent e) {
                // double-tap: snap the player back to (0, 0, 3.2) looking at the cube
                if (handle != 0) NativeBridge.nativeResetPlayer(handle);
                return true;
            }
            @Override public boolean onDown(MotionEvent e) { return true; }
        });
        surfaceView.setOnTouchListener(new View.OnTouchListener() {
            float lx, ly; int pid = -1; boolean multi = false;
            float downX, downY; long downT; float maxTravel;
            // touch-drag look: ~0.25 deg per dp; drag right turns right, drag up looks up
            final float lookScale = (float) Math.toRadians(0.25) / getResources().getDisplayMetrics().density;
            @Override public boolean onTouch(View v, MotionEvent e) {
                gd.onTouchEvent(e);
                switch (e.getActionMasked()) {
                    case MotionEvent.ACTION_DOWN:
                        lx = e.getX(); ly = e.getY(); pid = e.getPointerId(0); multi = false;
                        downX = lx; downY = ly; downT = e.getEventTime(); maxTravel = 0f; break;
                    case MotionEvent.ACTION_POINTER_DOWN:
                        multi = true; break;
                    case MotionEvent.ACTION_UP: {
                        // clean single-finger tap on the 3D scene -> ray-cast click of the cube (no UI)
                        float slop = 12f * getResources().getDisplayMetrics().density;
                        if (!multi && maxTravel < slop && e.getEventTime() - downT < 300) {
                            final float tx = e.getX(), ty = e.getY();
                            renderHandler.post(new Runnable() { @Override public void run() { if (handle != 0) NativeBridge.nativeOnTap(handle, tx, ty); } });
                        }
                        break; }
                    case MotionEvent.ACTION_CANCEL:
                        multi = true; break;
                    case MotionEvent.ACTION_POINTER_UP: {
                        int up = e.getActionIndex();
                        int idx = up == 0 ? 1 : 0;
                        lx = e.getX(idx); ly = e.getY(idx); pid = e.getPointerId(idx);
                        break; }
                    case MotionEvent.ACTION_MOVE: {
                        int idx = e.findPointerIndex(pid);
                        if (idx < 0) break;
                        float x = e.getX(idx), y = e.getY(idx);
                        float tr = (float) Math.hypot(x - downX, y - downY);
                        if (tr > maxTravel) maxTravel = tr;
                        if (e.getPointerCount() == 1 && maxTravel >= 4f * getResources().getDisplayMetrics().density) {
                            final float yaw = -(x - lx) * lookScale;
                            final float pitch = -(y - ly) * lookScale;
                            if (handle != 0) NativeBridge.nativeOnLookDelta(handle, yaw, pitch);
                        }
                        lx = x; ly = y;
                        break; }
                }
                return true;
            }
        });
    }

    @Override public void surfaceCreated(final SurfaceHolder holder) {
        final android.view.Surface s = holder.getSurface();
        final int w = surfaceView.getWidth(), h = surfaceView.getHeight();
        renderHandler.post(new Runnable() { @Override public void run() {
            NativeBridge.nativeSurfaceCreated(handle, s, w, h);
            surfaceReady = true;
        }});
    }
    @Override public void surfaceChanged(SurfaceHolder holder, int format, final int w, final int h) {
        renderHandler.post(new Runnable() { @Override public void run() { NativeBridge.nativeSurfaceChanged(handle, w, h); } });
    }
    @Override public void surfaceDestroyed(SurfaceHolder holder) {
        surfaceReady = false;
        // Must complete before the surface is released by the system.
        final java.util.concurrent.CountDownLatch latch = new java.util.concurrent.CountDownLatch(1);
        renderHandler.post(new Runnable() { @Override public void run() {
            NativeBridge.nativeSurfaceDestroyed(handle);
            latch.countDown();
        }});
        try { latch.await(2, java.util.concurrent.TimeUnit.SECONDS); } catch (InterruptedException ignored) {}
    }

    @Override public void doFrame(long t) {
        framePosted = false;
        if (!resumed) return;
        if (surfaceReady) renderHandler.post(frameRunnable);
        hud.setText(NativeBridge.nativeGetBackendInfo(handle));
        postFrame();
    }
    void postFrame() {
        if (!framePosted && resumed) { framePosted = true; Choreographer.getInstance().postFrameCallback(this); }
    }

    @Override protected void onResume() { super.onResume(); resumed = true; if (handle != 0) NativeBridge.nativeSetPaused(handle, false); postFrame(); }
    @Override protected void onPause() { super.onPause(); resumed = false; if (handle != 0) { NativeBridge.nativeSetPaused(handle, true); NativeBridge.nativeOnMoveAxes(handle, 0f, 0f); } Choreographer.getInstance().removeFrameCallback(this); framePosted = false; }
    @Override protected void onDestroy() {
        super.onDestroy();
        surfaceReady = false;
        final long h = handle; handle = 0;
        renderHandler.post(new Runnable() { @Override public void run() { NativeBridge.nativeDestroy(h); renderThread.quitSafely(); } });
    }
}
