package com.styx.pbrviz;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Paint;
import android.view.MotionEvent;
import android.view.View;

/** Translucent virtual thumb joystick. Tracks its own pointer so it works simultaneously with look/tap on the SurfaceView. */
public class JoystickView extends View {
    public interface Listener { void onAxes(float x, float y); }
    final Listener listener;
    final float density;
    final Paint ring = new Paint(Paint.ANTI_ALIAS_FLAG);
    final Paint fill = new Paint(Paint.ANTI_ALIAS_FLAG);
    final Paint knob = new Paint(Paint.ANTI_ALIAS_FLAG);
    float knobX, knobY;
    int pointerId = -1;

    public JoystickView(Context c, Listener l) {
        super(c);
        listener = l;
        density = c.getResources().getDisplayMetrics().density;
        ring.setStyle(Paint.Style.STROKE);
        ring.setStrokeWidth(2f * density);
        ring.setColor(0x66BFD3EA);
        fill.setColor(0x33101418);
        knob.setColor(0x998FC7FF);
    }

    @Override protected void onDraw(Canvas cv) {
        float cx = getWidth() / 2f, cy = getHeight() / 2f;
        float r = Math.min(cx, cy) - 2f * density;
        cv.drawCircle(cx, cy, r, fill);
        cv.drawCircle(cx, cy, r, ring);
        cv.drawCircle(cx + knobX, cy + knobY, 26f * density, knob);
    }

    void update(float x, float y) {
        float cx = getWidth() / 2f, cy = getHeight() / 2f;
        float max = Math.min(cx, cy) - 26f * density;
        float dx = x - cx, dy = y - cy;
        float len = (float) Math.hypot(dx, dy);
        if (len > max && len > 0f) { dx = dx / len * max; dy = dy / len * max; }
        knobX = dx; knobY = dy;
        float ax = max > 0 ? dx / max : 0f;
        float ay = max > 0 ? -dy / max : 0f; // screen up = forward
        // small dead zone
        if (Math.hypot(ax, ay) < 0.08) { ax = 0f; ay = 0f; }
        listener.onAxes(ax, ay);
        invalidate();
    }

    void release() {
        pointerId = -1;
        knobX = 0f; knobY = 0f;
        listener.onAxes(0f, 0f);
        invalidate();
    }

    @Override public boolean onTouchEvent(MotionEvent e) {
        switch (e.getActionMasked()) {
            case MotionEvent.ACTION_DOWN:
                pointerId = e.getPointerId(0);
                update(e.getX(), e.getY());
                return true;
            case MotionEvent.ACTION_MOVE: {
                int idx = e.findPointerIndex(pointerId);
                if (idx >= 0) update(e.getX(idx), e.getY(idx));
                return true; }
            case MotionEvent.ACTION_POINTER_UP:
                if (e.getPointerId(e.getActionIndex()) == pointerId) release();
                return true;
            case MotionEvent.ACTION_UP:
            case MotionEvent.ACTION_CANCEL:
                release();
                return true;
        }
        return true;
    }
}
