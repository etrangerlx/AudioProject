package com.audio.asr;

import android.content.res.AssetManager;

/** JNI 桥接：Whisper (MNN) 模型从 assets 内存加载 */
public final class WhisperJni {

    static {
        System.loadLibrary("asr_jni");
    }

    /** 从 assets 加载 whisper encoder/decoder、mel 滤波器、位置编码与词表；失败返回 0 并填充 err[0] */
    public static native long nativeCreate(AssetManager assets, int numThreads, String[] err);

    /** 识别 16-bit PCM；返回 UTF-8 文本，失败返回 null */
    public static native String nativeRecognize(long handle, short[] pcm, int sampleRate);

    public static native void nativeDestroy(long handle);

    private WhisperJni() {}

    public static long createFromAssets(AssetManager assets, String[] err) {
        return nativeCreate(assets, 4, err);
    }
}
