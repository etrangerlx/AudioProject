package com.audio.asr;

import android.Manifest;
import android.content.pm.PackageManager;
import android.content.res.AssetManager;
import android.media.AudioFormat;
import android.media.AudioRecord;
import android.media.MediaRecorder;
import android.os.Bundle;
import android.util.Log;
import android.widget.Button;
import android.widget.TextView;
import android.widget.Toast;

import androidx.annotation.NonNull;
import androidx.appcompat.app.AppCompatActivity;
import androidx.core.app.ActivityCompat;
import androidx.core.content.ContextCompat;

import java.util.ArrayList;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class MainActivity extends AppCompatActivity {

    private static final int REQ_RECORD = 1;
    private static final int SAMPLE_RATE = 16000;
    private static final int MAX_RECORD_MS = 30000;

    private TextView statusText;
    private TextView resultText;
    private TextView vadText;
    private TextView whisperText;
    private WaveformView waveformView;
    private Button recordBtn;
    private Button sampleBtn;
    private Button whisperBtn;

    private AudioRecord recorder;
    private volatile boolean micRunning = false;    // 进入界面即开启，驱动实时波形
    private volatile boolean capturing = false;     // 点击“开始录音”后累积 PCM 用于识别
    private volatile long captureDeadline = 0;
    private Thread micThread;

    private final ArrayList<Short> pcmBuf = new ArrayList<>();
    private final Object pcmLock = new Object();

    private long engineHandle = 0;
    private long whisperHandle = 0;
    private final ExecutorService inferExecutor = Executors.newSingleThreadExecutor();

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        statusText = findViewById(R.id.status_text);
        resultText = findViewById(R.id.result_text);
        vadText = findViewById(R.id.vad_text);
        whisperText = findViewById(R.id.whisper_text);
        waveformView = findViewById(R.id.waveform);
        recordBtn = findViewById(R.id.btn_record);
        sampleBtn = findViewById(R.id.btn_sample);
        whisperBtn = findViewById(R.id.btn_whisper);

        recordBtn.setOnClickListener(v -> {
            if (capturing) stopCapture();
            else startCapture();
        });
        sampleBtn.setOnClickListener(v -> recognizeSample());
        whisperBtn.setOnClickListener(v -> recognizeWhisperSample());

        requestPermissionAndInit();
    }

    private void requestPermissionAndInit() {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO)
                != PackageManager.PERMISSION_GRANTED) {
            ActivityCompat.requestPermissions(this,
                    new String[]{Manifest.permission.RECORD_AUDIO}, REQ_RECORD);
            return;
        }
        startMic();
        initEngine();
    }

    @Override
    public void onRequestPermissionsResult(int requestCode, @NonNull String[] permissions,
                                           @NonNull int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        if (requestCode == REQ_RECORD) {
            if (grantResults.length > 0 && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
                startMic();
                initEngine();
            } else {
                statusText.setText(R.string.status_no_permission);
            }
        }
    }

    @Override
    protected void onResume() {
        super.onResume();
        if (hasMicPermission()) startMic();
    }

    @Override
    protected void onPause() {
        super.onPause();
        stopMic();
    }

    private boolean hasMicPermission() {
        return ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO)
                == PackageManager.PERMISSION_GRANTED;
    }

    // ==================== 麦克风常驻线程：实时波形 + 按需累积 ====================

    private void startMic() {
        if (micRunning) return;
        micRunning = true;
        micThread = new Thread(this::micLoop, "mic-thread");
        micThread.start();
    }

    private void stopMic() {
        micRunning = false;
        capturing = false;
        if (micThread != null) {
            micThread.interrupt();
            micThread = null;
        }
    }

    private void micLoop() {
        final int minBuf = AudioRecord.getMinBufferSize(SAMPLE_RATE,
                AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT);
        if (minBuf <= 0) {
            micRunning = false;
            runOnUiThread(() -> statusText.setText(
                    getString(R.string.status_record_error, "minBufferSize<=0")));
            return;
        }
        final AudioRecord r = new AudioRecord(MediaRecorder.AudioSource.VOICE_RECOGNITION,
                SAMPLE_RATE, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT,
                minBuf * 4);
        if (r.getState() != AudioRecord.STATE_INITIALIZED) {
            micRunning = false;
            r.release();
            runOnUiThread(() -> statusText.setText(
                    getString(R.string.status_record_error, "init failed")));
            return;
        }
        recorder = r;
        try {
            r.startRecording();
        } catch (IllegalStateException e) {
            micRunning = false;
            r.release();
            recorder = null;
            runOnUiThread(() -> statusText.setText(
                    getString(R.string.status_record_error, "start failed")));
            return;
        }

        final short[] chunk = new short[1600];  // 100ms
        // SpeexDSP 预处理：10ms 子帧（16k 下 160 点，官方建议 10-20ms），默认开启降噪
        final long dsp = DspJni.nativeDspCreate(SAMPLE_RATE, SAMPLE_RATE / 100);
        // silero-vad：与识别同链路（降噪 + AGC 后的 PCM）做实时静音检测
        final long vad = VadJni.nativeVadCreate(getAssets());
        int dspLogCounter = 0;
        int vadSpeechFrames = 0;   // 连续高于阈值帧数（进入说话需 3 帧 ≈300ms）
        int vadSilFrames = 0;      // 连续低于阈值帧数（回落静音需 6 帧，防误断）
        boolean vadSpeech = false;
        while (micRunning) {
            final int n = r.read(chunk, 0, chunk.length);
            if (n > 0) {
                // 每 2 秒记录一次降噪前后 RMS，用于验证 SpeexDSP 链路生效
                final boolean logDsp = dsp != 0 && ++dspLogCounter >= 20;
                if (logDsp) dspLogCounter = 0;
                final double rmsBefore = logDsp ? pcmRms(chunk, n) : 0;
                if (dsp != 0) DspJni.nativeDspProcessFrame(dsp, chunk, 0, n);
                if (logDsp) Log.i("speex_dsp", String.format("rms before=%.1f after=%.1f",
                        rmsBefore, pcmRms(chunk, n)));
                agcApply(chunk, n);
                waveformView.addPcmFrame(chunk, 0, n);
                // VAD：100ms 帧内切 3 个 512 点块流式推理，带迟滞防抖刷新 UI
                if (vad != 0) {
                    final float prob = VadJni.nativeVadProcess(vad, chunk, 0, n);
                    if (prob >= 0) {
                        if (prob > 0.5f) { vadSpeechFrames++; vadSilFrames = 0; }
                        else { vadSilFrames++; vadSpeechFrames = 0; }
                        if (!vadSpeech && vadSpeechFrames >= 3) vadSpeech = true;
                        if (vadSpeech && vadSilFrames >= 6) vadSpeech = false;
                        final boolean speech = vadSpeech;
                        final float p = prob;
                        runOnUiThread(() -> {
                            vadText.setText(speech
                                    ? getString(R.string.vad_speaking, p)
                                    : getString(R.string.vad_silence, p));
                            vadText.setTextColor(speech ? 0xFF1B8A3A : 0xFF888888);
                        });
                    }
                }
                if (capturing) {
                    synchronized (pcmLock) {
                        for (int i = 0; i < n; ++i) pcmBuf.add(chunk[i]);
                    }
                    if (System.currentTimeMillis() >= captureDeadline) {
                        runOnUiThread(() -> {
                            if (capturing) stopCapture();
                        });
                    }
                }
            }
        }
        if (dsp != 0) DspJni.nativeDspDestroy(dsp);
        if (vad != 0) VadJni.nativeVadDestroy(vad);
        if (r.getRecordingState() == AudioRecord.RECORDSTATE_RECORDING) {
            try { r.stop(); } catch (IllegalStateException ignored) {}
        }
        r.release();
        recorder = null;
    }

    // ==================== 简易 AGC：快速压低、缓慢释放，避免大音量削波导致识别截断 ====================

    private static final float AGC_TARGET_RMS = 0.12f;   // 目标 RMS（满量程比例）
    private static final float AGC_MAX_GAIN = 8f;
    private static final float AGC_MIN_GAIN = 0.0625f;
    private float agcGain = 1f;

    private static double pcmRms(final short[] x, final int n) {
        double sum = 0;
        for (int i = 0; i < n; ++i) sum += (double) x[i] * x[i];
        return Math.sqrt(sum / n);
    }

    private void agcApply(final short[] chunk, final int n) {
        double sum = 0;
        int peak = 0;
        for (int i = 0; i < n; ++i) {
            final int s = chunk[i];
            sum += (double) s * s;
            final int a = s < 0 ? -s : s;
            if (a > peak) peak = a;
        }
        final float rms = (float) Math.sqrt(sum / Math.max(1, n)) / 32767f;
        final float peakF = peak / 32767f;
        float g = AGC_TARGET_RMS / Math.max(rms, 1e-4f);
        if (peakF > 1e-4f && g * peakF > 0.95f) g = 0.95f / peakF;  // 峰值限幅
        g = Math.max(AGC_MIN_GAIN, Math.min(AGC_MAX_GAIN, g));
        if (g < agcGain) {
            agcGain = g;                                // 音量突增：立即压低
        } else {
            agcGain = Math.min(g, agcGain * 1.05f);     // 音量回落：缓慢释放
        }
        for (int i = 0; i < n; ++i) {
            int v = (int) (chunk[i] * agcGain);
            if (v > 32767) v = 32767;
            else if (v < -32768) v = -32768;
            chunk[i] = (short) v;
        }
    }

    // ==================== 录音控制（仅控制是否累积识别数据） ====================

    private void startCapture() {
        if (engineHandle == 0) {
            Toast.makeText(this, R.string.msg_engine_not_ready, Toast.LENGTH_SHORT).show();
            return;
        }
        synchronized (pcmLock) {
            pcmBuf.clear();
        }
        capturing = true;
        captureDeadline = System.currentTimeMillis() + MAX_RECORD_MS;
        recordBtn.setText(R.string.btn_stop);
        statusText.setText(R.string.status_recording);
        resultText.setText("");
    }

    private void stopCapture() {
        if (!capturing) return;
        capturing = false;
        recordBtn.setText(R.string.btn_record);
        final short[] pcm;
        synchronized (pcmLock) {
            pcm = new short[pcmBuf.size()];
            for (int i = 0; i < pcm.length; ++i) pcm[i] = pcmBuf.get(i);
            pcmBuf.clear();
        }
        if (pcm.length == 0) {
            statusText.setText(R.string.status_ready);
            return;
        }
        statusText.setText(getString(R.string.status_infer, pcm.length));
        recognize(pcm);
    }

    private void initEngine() {
        statusText.setText(R.string.status_loading);
        inferExecutor.execute(() -> {
            AssetManager am = getAssets();
            String[] err = new String[1];
            final long h = AsrJni.createFromAssets(am, err);
            runOnUiThread(() -> {
                if (h != 0) {
                    engineHandle = h;
                    statusText.setText(R.string.status_ready);
                } else {
                    statusText.setText(getString(R.string.status_load_failed,
                            err[0] == null ? "unknown" : err[0]));
                }
            });
        });
    }

    private void recognize(final short[] pcm) {
        if (engineHandle == 0 || pcm.length == 0) return;
        final long h = engineHandle;
        inferExecutor.execute(() -> {
            final long t0 = System.currentTimeMillis();
            final String text = AsrJni.nativeRecognize(h, pcm, SAMPLE_RATE);
            final long cost = System.currentTimeMillis() - t0;
            runOnUiThread(() -> {
                statusText.setText(getString(R.string.status_done, cost));
                if (text == null || text.trim().isEmpty()) {
                    resultText.setText(R.string.result_empty);
                } else {
                    resultText.setText(text);
                }
            });
        });
    }

    /** debug 入口：识别 assets 中的示例 wav（与录音同一条链路） */
    private void recognizeSample() {
        if (engineHandle == 0) {
            Toast.makeText(this, R.string.msg_engine_not_ready, Toast.LENGTH_SHORT).show();
            return;
        }
        statusText.setText(R.string.status_reading_sample);
        inferExecutor.execute(() -> {
            final short[] wav = AsrJni.nativeReadWavAsset(getAssets(), "test.wav");
            if (wav == null || wav.length == 0) {
                runOnUiThread(() -> statusText.setText(
                        getString(R.string.status_record_error, "read test.wav failed")));
                return;
            }
            runOnUiThread(() -> statusText.setText(getString(R.string.status_infer, wav.length)));
            recognize(wav);
        });
    }

    /** Whisper (MNN) 懒加载并识别示例音频，与 CTC 链路互不干扰 */
    private void recognizeWhisperSample() {
        inferExecutor.execute(() -> {
            if (whisperHandle == 0) {
                runOnUiThread(() -> statusText.setText(R.string.status_whisper_loading));
                String[] err = new String[1];
                long h = WhisperJni.createFromAssets(getAssets(), err);
                if (h == 0) {
                    runOnUiThread(() -> statusText.setText(getString(R.string.status_load_failed,
                            err[0] == null ? "unknown" : err[0])));
                    return;
                }
                whisperHandle = h;
            }
            final short[] wav = AsrJni.nativeReadWavAsset(getAssets(), "test.wav");
            if (wav == null || wav.length == 0) {
                runOnUiThread(() -> statusText.setText(
                        getString(R.string.status_record_error, "read test.wav failed")));
                return;
            }
            final long t0 = System.currentTimeMillis();
            final String text = WhisperJni.nativeRecognize(whisperHandle, wav, SAMPLE_RATE);
            final long cost = System.currentTimeMillis() - t0;
            runOnUiThread(() -> {
                statusText.setText(getString(R.string.status_whisper_done, cost));
                whisperText.setText(text == null || text.trim().isEmpty()
                        ? getString(R.string.result_empty) : text);
            });
        });
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        stopMic();
        if (engineHandle != 0) {
            AsrJni.nativeDestroy(engineHandle);
            engineHandle = 0;
        }
        if (whisperHandle != 0) {
            WhisperJni.nativeDestroy(whisperHandle);
            whisperHandle = 0;
        }
        inferExecutor.shutdown();
    }
}
