const TARGET_SAMPLE_RATE = 16000;

/**
 * Decodes an audio file to a mono Float32Array at 16kHz,
 * the input format expected by Whisper.
 */
export async function decodeAudioFile(file: File): Promise<{
  samples: Float32Array;
  durationSec: number;
}> {
  const arrayBuffer = await file.arrayBuffer();

  const AudioCtx: typeof AudioContext =
    window.AudioContext ??
    (window as unknown as { webkitAudioContext: typeof AudioContext })
      .webkitAudioContext;

  if (!AudioCtx) {
    throw new Error("Web Audio API non disponibile in questo browser.");
  }

  const ctx = new AudioCtx();
  let decoded: AudioBuffer;
  try {
    decoded = await ctx.decodeAudioData(arrayBuffer.slice(0));
  } finally {
    await ctx.close().catch(() => {});
  }

  const channels = decoded.numberOfChannels;
  const inputRate = decoded.sampleRate;

  // Downmix to mono
  const monoLength = decoded.length;
  const mono = new Float32Array(monoLength);
  if (channels === 1) {
    mono.set(decoded.getChannelData(0));
  } else {
    const channelData: Float32Array[] = [];
    for (let c = 0; c < channels; c++) channelData.push(decoded.getChannelData(c));
    for (let i = 0; i < monoLength; i++) {
      let sum = 0;
      for (let c = 0; c < channels; c++) sum += channelData[c][i];
      mono[i] = sum / channels;
    }
  }

  if (inputRate === TARGET_SAMPLE_RATE) {
    return { samples: mono, durationSec: decoded.duration };
  }

  // Resample to 16kHz using an OfflineAudioContext
  const outLength = Math.ceil(decoded.duration * TARGET_SAMPLE_RATE);
  const offline = new OfflineAudioContext(1, outLength, TARGET_SAMPLE_RATE);
  const buffer = offline.createBuffer(1, mono.length, inputRate);
  buffer.copyToChannel(mono, 0);
  const src = offline.createBufferSource();
  src.buffer = buffer;
  src.connect(offline.destination);
  src.start(0);
  const rendered = await offline.startRendering();
  return {
    samples: rendered.getChannelData(0).slice(),
    durationSec: decoded.duration,
  };
}

export function formatDuration(totalSec: number): string {
  if (!Number.isFinite(totalSec) || totalSec < 0) return "0:00";
  const h = Math.floor(totalSec / 3600);
  const m = Math.floor((totalSec % 3600) / 60);
  const s = Math.floor(totalSec % 60);
  const mm = String(m).padStart(h > 0 ? 2 : 1, "0");
  const ss = String(s).padStart(2, "0");
  return h > 0 ? `${h}:${mm}:${ss}` : `${mm}:${ss}`;
}

export function formatBytes(bytes: number): string {
  if (!bytes) return "0 B";
  const units = ["B", "KB", "MB", "GB"];
  let i = 0;
  let value = bytes;
  while (value >= 1024 && i < units.length - 1) {
    value /= 1024;
    i++;
  }
  return `${value.toFixed(value < 10 && i > 0 ? 1 : 0)} ${units[i]}`;
}
