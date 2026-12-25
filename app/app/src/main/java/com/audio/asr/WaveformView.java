package com.audio.asr;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Paint;
import android.util.AttributeSet;
import android.view.View;

/** 实时滚动波形：每收到一帧振幅，左侧柱体左移一格，最新柱体画在最右侧 */
public class WaveformView extends View {

    private static final int COLUMN_COUNT = 96;
    private static final float MAX_AMPLITUDE = 32767f;

    private final float[] amplitudes = new float[COLUMN_COUNT];
    private final Paint barPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint idlePaint = new Paint(Paint.ANTI_ALIAS_FLAG);

    public WaveformView(Context context) {
        this(context, null);
    }

    public WaveformView(Context context, AttributeSet attrs) {
        super(context, attrs);
        barPaint.setColor(0xFF3D8BFF);
        idlePaint.setColor(0x33888888);
    }

    /** 录音线程调用，线程安全 */
    public void addPcmFrame(final short[] pcm, final int offset, final int length) {
        double sum = 0;
        for (int i = 0; i < length; ++i) {
            final float s = pcm[offset + i] / MAX_AMPLITUDE;
            sum += s * s;
        }
        final float rms = (float) Math.sqrt(sum / Math.max(1, length));
        // 归一化并限幅，让中小音量的波形更明显
        float amp = rms * 4f;
        if (amp > 1f) amp = 1f;
        System.arraycopy(amplitudes, 1, amplitudes, 0, COLUMN_COUNT - 1);
        amplitudes[COLUMN_COUNT - 1] = amp;
        postInvalidate();
    }

    /** 清空波形（开始新录音时） */
    public void reset() {
        java.util.Arrays.fill(amplitudes, 0f);
        postInvalidate();
    }

    @Override
    protected void onDraw(Canvas canvas) {
        super.onDraw(canvas);
        final int w = getWidth();
        final int h = getHeight();
        if (w <= 0 || h <= 0) return;
        final float slot = (float) w / COLUMN_COUNT;
        final float barWidth = Math.max(2f, slot * 0.6f);
        final float midY = h / 2f;
        boolean silent = true;
        for (int i = 0; i < COLUMN_COUNT; ++i) {
            final float amp = amplitudes[i];
            if (amp > 0.01f) {
                silent = false;
                final float barH = Math.max(barWidth, amp * (h - 8f));
                canvas.drawRect(i * slot + (slot - barWidth) / 2f, midY - barH / 2f,
                        i * slot + (slot + barWidth) / 2f, midY + barH / 2f, barPaint);
            } else {
                canvas.drawCircle(i * slot + slot / 2f, midY, 2f, idlePaint);
            }
        }
        // 全程静音时保持中轴线可见
        if (silent) {
            canvas.drawRect(0, midY - 1, w, midY + 1, idlePaint);
        }
    }
}
