package com.audio.asr;

import android.content.res.AssetManager;

import java.nio.charset.StandardCharsets;

/** JNI 桥接：模型从 assets 以内存缓冲加载，识别走 asr_sdk C API */
public final class AsrJni {

    static {
        System.loadLibrary("asr_jni");
    }

    /** 从 assets 加载模型与词表，返回引擎句柄；失败返回 0 并填充 err[0] */
    public static native long nativeCreate(AssetManager assets, int numThreads, String[] err);

    /** 识别 16-bit PCM；返回 UTF-8 文本，失败返回 null */
    public static native String nativeRecognize(long handle, short[] pcm, int sampleRate);

    /** 解析 assets 中的 16-bit PCM wav，返回采样点数组；失败返回 null */
    public static native short[] nativeReadWavAsset(AssetManager assets, String path);

    public static native void nativeDestroy(long handle);

    private AsrJni() {}

    /** 高层封装：加载引擎（阻塞，含 assets 读取） */
    public static long createFromAssets(AssetManager assets, String[] err) {
        return nativeCreate(assets, 4, err);
    }

    public static byte[] utf8(String s) {
        return s == null ? new byte[0] : s.getBytes(StandardCharsets.UTF_8);
    }
}
