package com.audio.asr;

import android.Manifest;
import android.content.pm.PackageManager;
import android.content.res.AssetManager;
import android.media.AudioFormat;
import android.media.AudioRecord;
import android.media.MediaRecorder;
import android.os.Bundle;
import android.widget.Button;
import android.widget.TextView;
import android.widget.Toast;

import androidx.annotation.NonNull;
import androidx.appcompat.app.AppCompatActivity;
import androidx.core.app.ActivityCompat;
import androidx.core.content.ContextCompat;

import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class MainActivity extends AppCompatActivity {

    private static final int REQ_RECORD = 1;
    private static final int SAMPLE_RATE = 16000;
    private static final int MAX_RECORD_MS = 30000;

    private TextView statusText;
    private TextView resultText;
    private WaveformView waveformView;
    private Button recordBtn;
    private Button sampleBtn;

    private AudioRecord recorder;
    private volatile boolean recording = false;
    private Thread recordThread;

    private long engineHandle = 0;
    private final ExecutorService inferExecutor = Executors.newSingleThreadExecutor();

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        statusText = findViewById(R.id.status_text);
        resultText = findViewById(R.id.result_text);
        recordBtn = findViewById(R.id.btn_record);
        sampleBtn = findViewById(R.id.btn_sample);
        waveformView = findViewById(R.id.waveform);

        recordBtn.setOnClickListener(v -> {
            if (recording) stopRecording();
            else startRecording();
        });
        sampleBtn.setOnClickListener(v -> recognizeSample());

        requestPermissionAndInit();
    }

    private void requestPermissionAndInit() {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO)
                != PackageManager.PERMISSION_GRANTED) {
            ActivityCompat.requestPermissions(this,
                    new String[]{Manifest.permission.RECORD_AUDIO}, REQ_RECORD);
            return;
        }
        initEngine();
    }

    @Override
    public void onRequestPermissionsResult(int requestCode, @NonNull String[] permissions,
                                           @NonNull int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        if (requestCode == REQ_RECORD) {
            if (grantResults.length > 0 && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
                initEngine();
            } else {
                statusText.setText(R.string.status_no_permission);
            }
        }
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

    private void startRecording() {
        if (engineHandle == 0) {
            Toast.makeText(this, R.string.msg_engine_not_ready, Toast.LENGTH_SHORT).show();
            return;
        }
        final int minBuf = AudioRecord.getMinBufferSize(SAMPLE_RATE,
                AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT);
        if (minBuf <= 0) {
            statusText.setText(getString(R.string.status_record_error, "minBufferSize<=0"));
            return;
        }
        recorder = new AudioRecord(MediaRecorder.AudioSource.MIC, SAMPLE_RATE,
                AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT, minBuf * 4);
        if (recorder.getState() != AudioRecord.STATE_INITIALIZED) {
            statusText.setText(getString(R.string.status_record_error, "init failed"));
            recorder.release();
            recorder = null;
            return;
        }
        recording = true;
        recordBtn.setText(R.string.btn_stop);
        statusText.setText(R.string.status_recording);
        resultText.setText("");
        waveformView.reset();

        final long deadline = System.currentTimeMillis() + MAX_RECORD_MS;
        recordThread = new Thread(() -> {
            final java.util.ArrayList<Short> buf = new java.util.ArrayList<>();
            final short[] chunk = new short[1600];  // 100ms
            recorder.startRecording();
            while (recording && System.currentTimeMillis() < deadline) {
                final int n = recorder.read(chunk, 0, chunk.length);
                if (n > 0) {
                    synchronized (buf) {
                        for (int i = 0; i < n; ++i) buf.add(chunk[i]);
                    }
                    waveformView.addPcmFrame(chunk, 0, n);
                }
            }
            if (recorder.getRecordingState() == AudioRecord.RECORDSTATE_RECORDING) {
                recorder.stop();
            }
            recorder.release();
            recorder = null;
            final short[] pcm;
            synchronized (buf) {
                pcm = new short[buf.size()];
                for (int i = 0; i < pcm.length; ++i) pcm[i] = buf.get(i);
            }
            runOnUiThread(() -> statusText.setText(getString(R.string.status_infer, pcm.length)));
            recognize(pcm);
        }, "record-thread");
        recordThread.start();
    }

    private void stopRecording() {
        recording = false;
        recordBtn.setText(R.string.btn_record);
    }

    private void recognize(final short[] pcm) {
        if (engineHandle == 0 || pcm.length == 0) return;
        final long h = engineHandle;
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
            recordBtn.setText(R.string.btn_record);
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

    @Override
    protected void onDestroy() {
        super.onDestroy();
        recording = false;
        if (engineHandle != 0) {
            AsrJni.nativeDestroy(engineHandle);
            engineHandle = 0;
        }
        inferExecutor.shutdown();
    }
}
