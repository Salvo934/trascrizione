/// <reference lib="webworker" />
import {
  pipeline,
  env,
  type AutomaticSpeechRecognitionPipeline,
  type ProgressCallback,
} from "@huggingface/transformers";

env.allowLocalModels = false;
env.useBrowserCache = true;

const SAMPLE_RATE = 16000;

type InitMessage = { type: "init"; model: string };
type TranscribeMessage = {
  type: "transcribe";
  audio: Float32Array;
  model: string;
  language?: string;
  task?: "transcribe" | "translate";
};

type Incoming = InitMessage | TranscribeMessage;

let pipe: AutomaticSpeechRecognitionPipeline | null = null;
let currentModel: string | null = null;
let loading: Promise<AutomaticSpeechRecognitionPipeline> | null = null;

function outText(out: unknown): string {
  if (out && typeof out === "object" && "text" in out) {
    return String((out as { text: string }).text ?? "").trim();
  }
  return "";
}

/**
 * We only use the WASM + fp32 path: WebGPU + quantizzato spesso resta
 * appeso o fallisce in modo poco chiaro in diversi browser.
 */
async function getPipeline(model: string) {
  if (pipe && currentModel === model) return pipe;
  if (loading && currentModel === model) return loading;

  currentModel = model;
  pipe = null;

  const progress_callback: ProgressCallback = (data) => {
    (self as unknown as Worker).postMessage({ type: "model-progress", data });
  };

  const dtype = {
    encoder_model: "fp32" as const,
    decoder_model_merged: "fp32" as const,
  };

  loading = pipeline("automatic-speech-recognition", model, {
    progress_callback,
    device: "wasm",
    dtype: dtype as Record<string, "fp32" | "fp16" | "q4">,
  }) as Promise<AutomaticSpeechRecognitionPipeline>;

  pipe = await loading;
  loading = null;
  (self as unknown as Worker).postMessage({
    type: "model-ready",
    model,
    device: "wasm",
  });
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
      if (msg.audio.length === 0) {
        (self as unknown as Worker).postMessage({
          type: "error",
          message: "Audio decodificato vuoto. Prova un altro file o un formato (mp3/wav).",
        });
        return;
      }

      const p = await getPipeline(msg.model);
      const seconds = msg.audio.length / SAMPLE_RATE;
      if (seconds < 0.3) {
        (self as unknown as Worker).postMessage({
          type: "error",
          message: "Registrazione troppo breve (meno di ~0,3s).",
        });
        return;
      }

      const started = performance.now();
      (self as unknown as Worker).postMessage({ type: "transcribe-start" });

      // Chunk solo se serve: l’algoritmo interno a finestre a volte dà problemi
      // su tracce corte; sotto 30s una sola passata è più prevedibile.
      const useChunks = seconds > 32;
      const baseOpts = {
        language: msg.language,
        task: msg.task ?? "transcribe",
        return_timestamps: false,
      } as const;

      const output = useChunks
        ? await p(msg.audio, {
            ...baseOpts,
            chunk_length_s: 30,
            stride_length_s: 5,
          })
        : await p(msg.audio, baseOpts);

      const text = outText(output);
      const elapsed = performance.now() - started;
      (self as unknown as Worker).postMessage({
        type: "result",
        output: { text },
        elapsedMs: elapsed,
      });
    }
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    (self as unknown as Worker).postMessage({ type: "error", message });
  }
});

export {};
