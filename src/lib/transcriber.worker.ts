/// <reference lib="webworker" />
import {
  pipeline,
  env,
  type AutomaticSpeechRecognitionPipeline,
  type ProgressCallback,
} from "@huggingface/transformers";
import { mergeAdjacentAsrSegments } from "./whisperMerge";

env.allowLocalModels = false;
env.useBrowserCache = true;

const SAMPLE_RATE = 16000;
/** Segmenti non sovrapposti (~30s) con testo che arriva a scorrere; il merge riduce ripetizioni sui tagli. */
const SEGMENT_SECONDS = 30;
const MIN_SEGMENT_SECONDS = 0.5;
const MIN_AUDIO_SECONDS = 0.3;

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
let lastDevice: "webgpu" | "wasm" = "wasm";

function outText(out: unknown): string {
  if (out && typeof out === "object" && "text" in out) {
    return String((out as { text: string }).text ?? "").trim();
  }
  return "";
}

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

/**
 * Carica Whisper: prova WebGPU + fp32 (necessario per tracce lunghe in tempi umani), altrimenti WASM.
 * Niente quantizzazione q4 (errori ONNX su alcuni browser).
 */
async function getPipeline(model: string): Promise<{
  p: AutomaticSpeechRecognitionPipeline;
  device: "webgpu" | "wasm";
}> {
  if (pipe && currentModel === model) {
    return { p: pipe, device: lastDevice };
  }

  currentModel = model;
  pipe = null;

  const progress_callback: ProgressCallback = (data) => {
    (self as unknown as Worker).postMessage({ type: "model-progress", data });
  };

  const dtype = {
    encoder_model: "fp32" as const,
    decoder_model_merged: "fp32" as const,
  };
  const baseOpts = {
    progress_callback,
    dtype: dtype as Record<string, "fp32" | "fp16" | "q4">,
  };

  const run = (device: "webgpu" | "wasm") =>
    pipeline("automatic-speech-recognition", model, {
      ...baseOpts,
      device,
    }) as Promise<AutomaticSpeechRecognitionPipeline>;

  if (await detectWebGPU()) {
    try {
      const p = await run("webgpu");
      pipe = p;
      lastDevice = "webgpu";
      (self as unknown as Worker).postMessage({
        type: "model-ready",
        model,
        device: "webgpu",
      });
      return { p, device: "webgpu" };
    } catch {
      pipe = null;
    }
  }

  const p = await run("wasm");
  pipe = p;
  lastDevice = "wasm";
  (self as unknown as Worker).postMessage({
    type: "model-ready",
    model,
    device: "wasm",
  });
  return { p, device: "wasm" };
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

      const seconds = msg.audio.length / SAMPLE_RATE;
      if (seconds < MIN_AUDIO_SECONDS) {
        (self as unknown as Worker).postMessage({
          type: "error",
          message: "Registrazione troppo breve (meno di ~0,3s).",
        });
        return;
      }

      const { p } = await getPipeline(msg.model);
      const started = performance.now();

      const segSamples = Math.floor(SEGMENT_SECONDS * SAMPLE_RATE);
      const minSamples = Math.floor(MIN_SEGMENT_SECONDS * SAMPLE_RATE);
      const totalSegments = Math.max(
        1,
        Math.ceil(msg.audio.length / segSamples),
      );

      (self as unknown as Worker).postMessage({
        type: "transcribe-start",
        totalSegments,
        totalAudioSec: seconds,
      });

      const lang = msg.language?.trim();
      const asrOpts = {
        return_timestamps: false as const,
        task: msg.task ?? "transcribe",
        ...(lang ? { language: lang } : {}),
      };

      let accum = "";
      const chunks: { timestamp: [number, number | null]; text: string }[] = [];

      for (let i = 0; i < totalSegments; i++) {
        const from = i * segSamples;
        const to = Math.min(from + segSamples, msg.audio.length);
        if (to - from < minSamples) break;

        const timeFromSec = from / SAMPLE_RATE;
        const timeToSec = to / SAMPLE_RATE;

        (self as unknown as Worker).postMessage({
          type: "segment-progress",
          segmentIndex: i + 1,
          totalSegments,
          timeFromSec,
          timeToSec,
        });

        const piece = msg.audio.subarray(from, to);
        const raw = outText(await p(piece, asrOpts));
        if (raw) {
          const { merged } = mergeAdjacentAsrSegments(accum, raw);
          accum = merged;
          chunks.push({ timestamp: [timeFromSec, timeToSec], text: raw });
        }

        const textSoFar = accum.replace(/\s+/g, " ").trim();
        (self as unknown as Worker).postMessage({
          type: "partial",
          text: textSoFar,
          chunks: [...chunks],
          segmentIndex: i + 1,
          totalSegments,
        });
      }

      const text = accum.replace(/\s+/g, " ").trim();
      const elapsed = performance.now() - started;
      (self as unknown as Worker).postMessage({
        type: "result",
        output: { text, chunks },
        elapsedMs: elapsed,
      });
    }
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    (self as unknown as Worker).postMessage({ type: "error", message });
  }
});

export {};
