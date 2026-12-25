package com.audio.asr;

import android.content.res.AssetManager;

/** JNI 桥接：silero-vad 流式静音检测（MNN 推理） */
public final class VadJni {

    static {
        System.loadLibrary("asr_jni");
    }

    /** 从 assets 加载 silero_vad.mnn，返回引擎句柄；失败返回 0 */
    public static native long nativeVadCreate(AssetManager assets);

    /** 喂入一段 16-bit PCM，返回最近一块（512 点）语音概率 [0,1]；失败返回 -1 */
    public static native float nativeVadProcess(long handle, short[] pcm, int offset, int len);

    public static native void nativeVadDestroy(long handle);

    private VadJni() {}
}
