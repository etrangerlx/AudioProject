package com.audio.asr;

/** JNI 桥接：SpeexDSP 语音预处理（噪声抑制等），与 AsrJni 共用 libasr_jni.so */
public final class DspJni {

    static {
        System.loadLibrary("asr_jni");
    }

    /**
     * 创建预处理状态。
     * @param sampleRate 采样率（如 16000）
     * @param frameSize  每子帧采样点数，官方建议 10-20ms（16k 下 160/320 点）
     * @return 句柄，失败返回 0
     */
    public static native long nativeDspCreate(int sampleRate, int frameSize);

    /** 对 pcm[offset, offset+len) 按 frameSize 子帧原地降噪，尾部不足一帧的部分不处理 */
    public static native void nativeDspProcessFrame(long handle, short[] pcm, int offset, int len);

    public static native void nativeDspDestroy(long handle);

    private DspJni() {}
}