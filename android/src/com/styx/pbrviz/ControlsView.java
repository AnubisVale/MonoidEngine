package com.styx.pbrviz;

import android.content.Context;
import android.graphics.drawable.GradientDrawable;
import android.view.Gravity;
import android.widget.LinearLayout;
import android.widget.SeekBar;
import android.widget.TextView;

import java.util.Locale;

/** Minimal collapsible drawer with only the core PBR material/light tweaks. */
public class ControlsView extends LinearLayout {
    final long handle;
    final float density;
    static final int ACCENT = 0xFF8FC7FF;

    public ControlsView(Context c, long h) {
        super(c);
        handle = h;
        density = c.getResources().getDisplayMetrics().density;
        setOrientation(VERTICAL);
        GradientDrawable bg = new GradientDrawable();
        bg.setColor(0xC8101318);
        bg.setCornerRadii(new float[]{dp(22), dp(22), dp(22), dp(22), 0, 0, 0, 0});
        setBackground(bg);
        setPadding(dp(12), dp(8), dp(12), dp(10));
        slider("Metallic", 2, 0f, 1f, "%.2f");
        slider("Roughness", 3, 0.04f, 1f, "%.2f");
        slider("Base Hue", 4, 0f, 360f, "%.0f°");
        slider("Exposure", 10, -2f, 3f, "%+.2f EV");
        slider("Light Azimuth", 11, -180f, 180f, "%.0f°");
    }

    int dp(float v) { return (int) (v * density + 0.5f); }

    public static GradientDrawable roundRect(int color, float radius) {
        GradientDrawable d = new GradientDrawable();
        d.setColor(color);
        d.setCornerRadius(radius);
        return d;
    }

    void slider(final String name, final int id, final float min, final float max, final String fmt) {
        LinearLayout row = new LinearLayout(getContext());
        row.setOrientation(HORIZONTAL);
        row.setGravity(Gravity.CENTER_VERTICAL);
        TextView l = new TextView(getContext());
        l.setText(name); l.setTextColor(0xFFD5DDEA); l.setTextSize(12);
        row.addView(l, new LayoutParams(dp(104), -2));
        final SeekBar sb = new SeekBar(getContext());
        sb.setMax(1000);
        float v0 = NativeBridge.nativeGetParam(handle, id);
        sb.setProgress(Math.max(0, Math.min(1000, Math.round((v0 - min) / (max - min) * 1000f))));
        row.addView(sb, new LayoutParams(0, -2, 1f));
        final TextView val = new TextView(getContext());
        val.setTextColor(ACCENT); val.setTextSize(12); val.setGravity(Gravity.END);
        val.setText(String.format(Locale.US, fmt, v0));
        row.addView(val, new LayoutParams(dp(64), -2));
        addView(row, new LayoutParams(-1, -2));
        sb.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            @Override public void onProgressChanged(SeekBar s, int p, boolean fromUser) {
                if (!fromUser) return;
                float v = min + (max - min) * p / 1000f;
                NativeBridge.nativeSetParam(handle, id, v);
                val.setText(String.format(Locale.US, fmt, v));
            }
            @Override public void onStartTrackingTouch(SeekBar s) {}
            @Override public void onStopTrackingTouch(SeekBar s) {}
        });
    }
}
