/// <reference lib="webworker" />
import {
  pipeline,
  env,
  type AutomaticSpeechRecognitionPipeline,
  type ProgressCallback,
} from "@huggingface/transformers";

// Keep models cached across sessions in the browser
env.allowLocalModels = false;
env.useBrowserCache = true;

type InitMessage = { type: "init"; model: string };
type TranscribeMessage = {
  type: "transcribe";
  audio: Float32Array;
  model: string;
  language?: string;
  task?: "transcribe" | "translate";
  returnTimestamps?: boolean;
};

type Incoming = InitMessage | TranscribeMessage;

let pipe: AutomaticSpeechRecognitionPipeline | null = null;
let currentModel: string | null = null;
let loading: Promise<AutomaticSpeechRecognitionPipeline> | null = null;

async function detectWebGPU(): Promise<boolean> {
  try {
    const gpu = (navigator as unknown as { gpu?: { requestAdapter(): Promise<unknown | null> } }).gpu;
    if (!gpu) return false;
    const adapter = await gpu.requestAdapter();
    return !!adapter;
  } catch {
    return false;
  }
}

async function getPipeline(model: string) {
  if (pipe && currentModel === model) return pipe;
  if (loading && currentModel === model) return loading;

  currentModel = model;
  pipe = null;

  const progress_callback: ProgressCallback = (data) => {
    (self as unknown as Worker).postMessage({ type: "model-progress", data });
  };

  const hasWebGPU = await detectWebGPU();
  const device: "webgpu" | "wasm" = hasWebGPU ? "webgpu" : "wasm";

  // Per-part dtypes. On WASM the quantized variants of whisper sometimes miss
  // required scales ("Missing required scale ... weight_merged_0_scale"), so
  // we stick to fp32 which every ONNX build supports. On WebGPU we use the
  // fp16 encoder + q4 decoder combo recommended by the transformers.js
  // whisper-web example.
  const dtype = hasWebGPU
    ? { encoder_model: "fp16", decoder_model_merged: "q4" }
    : { encoder_model: "fp32", decoder_model_merged: "fp32" };

  loading = pipeline("automatic-speech-recognition", model, {
    progress_callback,
    device,
    dtype: dtype as Record<string, "fp32" | "fp16" | "q4">,
  }) as Promise<AutomaticSpeechRecognitionPipeline>;

  pipe = await loading;
  loading = null;
  (self as unknown as Worker).postMessage({ type: "model-ready", model, device });
  return pipe;
}

self.addEventListener("message", async (event: MessageEvent<Incoming>) => {
  const msg = event.data;
  try {
    if (msg.type === "init") {
      await getPipeline(msg.model);
      return;
    }

    if (msg.type === "transcribe") {
      const p = await getPipeline(msg.model);

      const started = performance.now();
      (self as unknown as Worker).postMessage({ type: "transcribe-start" });

      const output = await p(msg.audio, {
        chunk_length_s: 30,
        stride_length_s: 5,
        language: msg.language,
        task: msg.task ?? "transcribe",
        return_timestamps: msg.returnTimestamps ?? true,
      });

      const elapsed = performance.now() - started;
      (self as unknown as Worker).postMessage({
        type: "result",
        output,
        elapsedMs: elapsed,
      });
    }
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    (self as unknown as Worker).postMessage({ type: "error", message });
  }
});

export {};
