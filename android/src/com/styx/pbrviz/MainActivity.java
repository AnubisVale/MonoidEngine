package com.styx.pbrviz;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.Context;
import android.content.DialogInterface;
import android.graphics.drawable.GradientDrawable;
import android.os.Bundle;
import android.os.Handler;
import android.os.HandlerThread;
import android.text.InputType;
import android.view.Choreographer;
import android.view.GestureDetector;
import android.view.Gravity;
import android.view.KeyEvent;
import android.view.MotionEvent;
import android.view.SurfaceHolder;
import android.view.SurfaceView;
import android.view.View;
import android.view.WindowManager;
import android.view.inputmethod.EditorInfo;
import android.view.inputmethod.InputMethodManager;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.TextView;
import java.io.File;

public class MainActivity extends Activity implements SurfaceHolder.Callback, Choreographer.FrameCallback {
    long handle;
    SurfaceView surfaceView;
    TextView hud;
    TextView modeBtn;
    int lastMode = -1;
    static final String[] MODE_LABELS = { "WALK", "FLY", "NOCLIP", "0G" };
    HandlerThread renderThread;
    Handler renderHandler;
    AlertDialog activeKeyboardDialog;
    volatile boolean surfaceReady = false;
    volatile boolean resumed = false;
    volatile boolean framePosted = false;
    final Runnable frameRunnable = new Runnable() {
        @Override public void run() {
            if (surfaceReady && handle != 0) NativeBridge.nativeRender(handle);
        }
    };

    static GradientDrawable pill(int color, float radiusPx) {
        GradientDrawable d = new GradientDrawable();
        d.setColor(color);
        d.setCornerRadius(radiusPx);
        return d;
    }

    @Override protected void onCreate(Bundle b) {
        super.onCreate(b);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        File extBase = getExternalFilesDir(null);
        File logDir = new File(extBase != null ? extBase : getFilesDir(), "logs");
        logDir.mkdirs();
        NativeBridge.nativeInitLogging(logDir.getAbsolutePath());
        handle = NativeBridge.nativeCreate();
        renderThread = new HandlerThread("pbrviz-render");
        renderThread.start();
        renderHandler = new Handler(renderThread.getLooper());

        FrameLayout root = new FrameLayout(this);
        root.setBackgroundColor(0xFF000000);
        surfaceView = new SurfaceView(this);
        surfaceView.getHolder().addCallback(this);
        root.addView(surfaceView, new FrameLayout.LayoutParams(-1, -1));

        hud = new TextView(this);
        hud.setTextColor(0xFFE8EEF7);
        hud.setTextSize(12);
        hud.setBackground(pill(0xB0141820, dp(18)));
        hud.setPadding(dp(14), dp(7), dp(14), dp(7));
        hud.setText("starting…");
        FrameLayout.LayoutParams hp = new FrameLayout.LayoutParams(-2, -2, Gravity.TOP | Gravity.START);
        hp.setMargins(dp(12), dp(36), 0, 0);
        root.addView(hud, hp);

        JoystickView joystick = new JoystickView(this, new JoystickView.Listener() {
            @Override public void onAxes(float x, float y) { if (handle != 0) NativeBridge.nativeOnMoveAxes(handle, x, y); }
        });
        FrameLayout.LayoutParams jp = new FrameLayout.LayoutParams(dp(136), dp(136), Gravity.BOTTOM | Gravity.START);
        jp.setMargins(dp(20), 0, 0, dp(28));
        root.addView(joystick, jp);

        TextView jumpBtn = new TextView(this);
        jumpBtn.setText("JUMP");
        jumpBtn.setTextColor(0xFFE8EEF7);
        jumpBtn.setTextSize(13);
        jumpBtn.setGravity(Gravity.CENTER);
        jumpBtn.setBackground(pill(0xB81C2636, dp(32)));
        jumpBtn.setOnTouchListener(new View.OnTouchListener() {
            @Override public boolean onTouch(View v, MotionEvent e) {
                if (e.getActionMasked() == MotionEvent.ACTION_DOWN) {
                    v.setAlpha(0.7f);
                    if (handle != 0) NativeBridge.nativeOnJump(handle);
                    return true;
                } else if (e.getActionMasked() == MotionEvent.ACTION_UP || e.getActionMasked() == MotionEvent.ACTION_CANCEL) {
                    v.setAlpha(1.0f);
                    return true;
                }
                return true;
            }
        });
        FrameLayout.LayoutParams jbp = new FrameLayout.LayoutParams(dp(72), dp(64), Gravity.BOTTOM | Gravity.END);
        jbp.setMargins(0, 0, dp(20), dp(36));
        root.addView(jumpBtn, jbp);

        modeBtn = new TextView(this);
        modeBtn.setText("WALK");
        modeBtn.setTextColor(0xFFD8E6FF);
        modeBtn.setTextSize(11);
        modeBtn.setGravity(Gravity.CENTER);
        modeBtn.setBackground(pill(0xB0141820, dp(18)));
        modeBtn.setPadding(dp(12), dp(6), dp(12), dp(6));
        modeBtn.setOnClickListener(new View.OnClickListener() {
            @Override public void onClick(View v) {
                if (handle != 0) NativeBridge.nativeOnCycleMode(handle);
            }
        });
        FrameLayout.LayoutParams mbp = new FrameLayout.LayoutParams(dp(72), dp(36), Gravity.BOTTOM | Gravity.END);
        mbp.setMargins(0, 0, dp(20), dp(108));
        root.addView(modeBtn, mbp);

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

    void showFieldKeyboardDialog(String payload) {
        String[] parts = payload.split("\\|", 7);
        if (parts.length < 7) return;
        final int entityIdx = Integer.parseInt(parts[0]);
        final int entityGen = Integer.parseInt(parts[1]);
        final int component = Integer.parseInt(parts[2]);
        final int fieldIdx = Integer.parseInt(parts[3]);
        final boolean isInt = "1".equals(parts[4]);
        final String label = parts[5];
        final String currentText = parts[6];

        if (activeKeyboardDialog != null && activeKeyboardDialog.isShowing()) {
            activeKeyboardDialog.dismiss();
        }

        final EditText input = new EditText(this);
        input.setInputType(isInt
            ? (InputType.TYPE_CLASS_NUMBER | InputType.TYPE_NUMBER_FLAG_SIGNED)
            : (InputType.TYPE_CLASS_NUMBER | InputType.TYPE_NUMBER_FLAG_SIGNED | InputType.TYPE_NUMBER_FLAG_DECIMAL));
        input.setImeOptions(EditorInfo.IME_ACTION_DONE);
        input.setSingleLine(true);
        input.setText(currentText);
        input.setSelectAllOnFocus(true);
        input.setPadding(dp(18), dp(14), dp(18), dp(14));

        final Runnable commit = new Runnable() {
            @Override public void run() {
                String txt = input.getText().toString().trim();
                try {
                    if (isInt) {
                        int iv = Integer.parseInt(txt);
                        if (handle != 0) NativeBridge.nativeSubmitFieldEdit(handle, entityIdx, entityGen, component, fieldIdx, true, (float) iv, iv);
                    } else {
                        float fv = Float.parseFloat(txt);
                        if (handle != 0) NativeBridge.nativeSubmitFieldEdit(handle, entityIdx, entityGen, component, fieldIdx, false, fv, Math.round(fv));
                    }
                } catch (NumberFormatException ignored) {}
                InputMethodManager imm = (InputMethodManager) getSystemService(Context.INPUT_METHOD_SERVICE);
                if (imm != null) imm.hideSoftInputFromWindow(input.getWindowToken(), 0);
                if (activeKeyboardDialog != null) activeKeyboardDialog.dismiss();
                hideSystemUi();
            }
        };

        AlertDialog.Builder builder = new AlertDialog.Builder(this, android.R.style.Theme_Material_Dialog_Alert);
        builder.setTitle(label);
        builder.setView(input);
        builder.setPositiveButton("Apply", new DialogInterface.OnClickListener() {
            @Override public void onClick(DialogInterface d, int which) { commit.run(); }
        });
        builder.setNegativeButton("Cancel", new DialogInterface.OnClickListener() {
            @Override public void onClick(DialogInterface d, int which) {
                InputMethodManager imm = (InputMethodManager) getSystemService(Context.INPUT_METHOD_SERVICE);
                if (imm != null) imm.hideSoftInputFromWindow(input.getWindowToken(), 0);
                hideSystemUi();
            }
        });
        builder.setOnDismissListener(new DialogInterface.OnDismissListener() {
            @Override public void onDismiss(DialogInterface d) { hideSystemUi(); }
        });

        input.setOnEditorActionListener(new TextView.OnEditorActionListener() {
            @Override public boolean onEditorAction(TextView v, int actionId, KeyEvent event) {
                if (actionId == EditorInfo.IME_ACTION_DONE) {
                    commit.run();
                    return true;
                }
                return false;
            }
        });

        activeKeyboardDialog = builder.create();
        if (activeKeyboardDialog.getWindow() != null) {
            activeKeyboardDialog.getWindow().setSoftInputMode(WindowManager.LayoutParams.SOFT_INPUT_STATE_ALWAYS_VISIBLE);
        }
        activeKeyboardDialog.show();
        input.requestFocus();
        input.selectAll();
        InputMethodManager imm = (InputMethodManager) getSystemService(Context.INPUT_METHOD_SERVICE);
        if (imm != null) imm.showSoftInput(input, InputMethodManager.SHOW_IMPLICIT);
    }

    void setupTouch() {
        final GestureDetector gd = new GestureDetector(this, new GestureDetector.SimpleOnGestureListener() {
            @Override public boolean onDoubleTap(MotionEvent e) {
                if (handle != 0) NativeBridge.nativeResetPlayer(handle);
                return true;
            }
            @Override public boolean onDown(MotionEvent e) { return true; }
        });
        surfaceView.setOnTouchListener(new View.OnTouchListener() {
            float lx, ly; int pid = -1; boolean multi = false; boolean uiCaptured = false;
            float downX, downY; long downT; float maxTravel;
            final float lookScale = (float) Math.toRadians(0.25) / getResources().getDisplayMetrics().density;
            @Override public boolean onTouch(View v, MotionEvent e) {
                switch (e.getActionMasked()) {
                    case MotionEvent.ACTION_DOWN:
                        lx = e.getX(); ly = e.getY(); pid = e.getPointerId(0); multi = false;
                        downX = lx; downY = ly; downT = e.getEventTime(); maxTravel = 0f;
                        uiCaptured = (handle != 0) && NativeBridge.nativeOnPointerDown(handle, lx, ly);
                        if (!uiCaptured) gd.onTouchEvent(e);
                        break;
                    case MotionEvent.ACTION_POINTER_DOWN:
                        multi = true;
                        if (!uiCaptured) gd.onTouchEvent(e);
                        break;
                    case MotionEvent.ACTION_UP: {
                        if (uiCaptured) {
                            uiCaptured = false;
                            if (handle != 0) NativeBridge.nativeOnPointerUp(handle);
                        } else {
                            gd.onTouchEvent(e);
                            float slop = 12f * getResources().getDisplayMetrics().density;
                            if (!multi && maxTravel < slop && e.getEventTime() - downT < 300) {
                                final float tx = e.getX(), ty = e.getY();
                                renderHandler.post(new Runnable() { @Override public void run() { if (handle != 0) NativeBridge.nativeOnTap(handle, tx, ty); } });
                            }
                        }
                        break; }
                    case MotionEvent.ACTION_CANCEL:
                        if (uiCaptured) {
                            uiCaptured = false;
                            if (handle != 0) NativeBridge.nativeOnPointerUp(handle);
                        }
                        multi = true;
                        break;
                    case MotionEvent.ACTION_POINTER_UP: {
                        int up = e.getActionIndex();
                        int idx = up == 0 ? 1 : 0;
                        lx = e.getX(idx); ly = e.getY(idx); pid = e.getPointerId(idx);
                        break; }
                    case MotionEvent.ACTION_MOVE: {
                        int idx = e.findPointerIndex(pid);
                        if (idx < 0) break;
                        float x = e.getX(idx), y = e.getY(idx);
                        if (uiCaptured) {
                            if (handle != 0) NativeBridge.nativeOnPointerDrag(handle, x, y);
                        } else {
                            gd.onTouchEvent(e);
                            float tr = (float) Math.hypot(x - downX, y - downY);
                            if (tr > maxTravel) maxTravel = tr;
                            if (e.getPointerCount() == 1 && maxTravel >= 4f * getResources().getDisplayMetrics().density) {
                                final float yaw = -(x - lx) * lookScale;
                                final float pitch = -(y - ly) * lookScale;
                                if (handle != 0) NativeBridge.nativeOnLookDelta(handle, yaw, pitch);
                            }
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
        if (handle != 0) {
            hud.setText(NativeBridge.nativeGetBackendInfo(handle));
            int m = NativeBridge.nativeGetLocomotionMode(handle);
            if (m != lastMode && m >= 0 && m < MODE_LABELS.length) {
                lastMode = m;
                modeBtn.setText(MODE_LABELS[m]);
            }
            String kbdReq = NativeBridge.nativePollKeyboardRequest(handle);
            if (kbdReq != null && !kbdReq.isEmpty()) {
                showFieldKeyboardDialog(kbdReq);
            }
        }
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
