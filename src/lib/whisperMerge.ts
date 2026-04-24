/**
 * Stessa formula della finestra in @huggingface/transformers (_call_whisper)
 * per stimare il numero di passaggi sui mel chunk.
 */
export function countWhisperWindows(
  numSamples: number,
  sampleRate: number,
  chunkLengthS: number,
  strideLengthS: number,
): number {
  const window = Math.floor(sampleRate * chunkLengthS);
  const stride = Math.floor(sampleRate * strideLengthS);
  if (numSamples <= 0) return 0;
  if (numSamples <= window) return 1;
  const jump = window - 2 * stride;
  if (jump <= 0) return 1;
  let count = 0;
  let offset = 0;
  while (true) {
    count += 1;
    const offsetEnd = offset + window;
    if (offsetEnd >= numSamples) break;
    offset += jump;
  }
  return count;
}

type RawChunk = {
  text?: string;
  timestamp?: [number | null, number | null] | null;
};

/** Pulisce spazi e produce chunk con timestamp [t0, t1] in secondi (globali). */
export function normalizeWhisperAsr(
  text: string,
  chunks: RawChunk[] | undefined,
  totalDurationSec: number,
): { text: string; chunks: { timestamp: [number, number | null]; text: string }[] } {
  const collapse = (s: string) => s.replace(/\s+/g, " ").trim();

  if (!Array.isArray(chunks) || chunks.length === 0) {
    const t = collapse(text);
    if (!t) {
      return { text: "", chunks: [] };
    }
    return {
      text: t,
      chunks: [{ timestamp: [0, totalDurationSec], text: t }],
    };
  }

  const out: { timestamp: [number, number | null]; text: string }[] = [];
  for (let i = 0; i < chunks.length; i++) {
    const c = chunks[i];
    const piece = collapse(c.text ?? "");
    if (!piece) continue;
    let t0 = c.timestamp?.[0];
    let t1 = c.timestamp?.[1];
    if (t0 == null || Number.isNaN(t0)) t0 = 0;
    if (t1 == null || Number.isNaN(t1) || t1 < t0) {
      const nextT0 = chunks[i + 1]?.timestamp?.[0];
      t1 =
        nextT0 != null && !Number.isNaN(nextT0)
          ? nextT0
          : i === chunks.length - 1
            ? totalDurationSec
            : t0;
    }
    if (i === chunks.length - 1 && t1 > totalDurationSec) {
      t1 = totalDurationSec;
    }
    out.push({ timestamp: [t0, t1], text: piece });
  }

  const fromPhraseChunks = out.map((x) => x.text).join(" ");
  const fromPipeline = collapse(text);
  const fullText = fromPipeline || fromPhraseChunks;
  return { text: fullText, chunks: out };
}

const MAX_WORD_OVERLAP = 32;

/**
 * Unisce il testo del segmento successivo al cumulato rimuovendo
 * l’eventuale ripetizione a cavallo del taglio (confronto su parole, case-insensitive).
 */
export function mergeAdjacentAsrSegments(
  previous: string,
  nextRaw: string,
): { merged: string; added: string } {
  const a = previous.replace(/\s+/g, " ").trim();
  const b = nextRaw.replace(/\s+/g, " ").trim();
  if (!b) {
    return { merged: a, added: "" };
  }
  if (!a) {
    return { merged: b, added: b };
  }
  const aw = a.split(/\s+/);
  const bw = b.split(/\s+/);
  const maxK = Math.min(aw.length, bw.length, MAX_WORD_OVERLAP);
  for (let k = maxK; k >= 1; k--) {
    let ok = true;
    for (let j = 0; j < k; j++) {
      if (aw[aw.length - k + j].toLowerCase() !== bw[j].toLowerCase()) {
        ok = false;
        break;
      }
    }
    if (ok) {
      const rest = bw.slice(k).join(" ");
      if (!rest) {
        return { merged: a, added: "" };
      }
      return { merged: `${a} ${rest}`, added: rest };
    }
  }
  return { merged: `${a} ${b}`, added: b };
}
