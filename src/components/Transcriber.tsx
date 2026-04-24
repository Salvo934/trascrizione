"use client";

import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ChangeEvent,
  type DragEvent,
} from "react";
import { decodeAudioFile, formatBytes, formatDuration } from "@/lib/audio";

type ChunkWithTs = { timestamp: [number, number | null]; text: string };
type WhisperOutput = { text: string; chunks?: ChunkWithTs[] };

type Status =
  | { kind: "idle" }
  | { kind: "decoding" }
  | { kind: "loading-model"; loaded: number; total: number; file?: string }
  | { kind: "transcribing" }
  | { kind: "done"; elapsedSec: number }
  | { kind: "error"; message: string };

const MODELS = [
  { id: "onnx-community/whisper-tiny", label: "Tiny (~40 MB, veloce)" },
  { id: "onnx-community/whisper-base", label: "Base (~80 MB, consigliato)" },
  { id: "onnx-community/whisper-small", label: "Small (~250 MB, più preciso)" },
];

const LANGUAGES = [
  { id: "", label: "Rilevamento automatico" },
  { id: "italian", label: "Italiano" },
  { id: "english", label: "Inglese" },
  { id: "spanish", label: "Spagnolo" },
  { id: "french", label: "Francese" },
  { id: "german", label: "Tedesco" },
  { id: "portuguese", label: "Portoghese" },
  { id: "chinese", label: "Cinese" },
  { id: "japanese", label: "Giapponese" },
];

export default function Transcriber() {
  const [file, setFile] = useState<File | null>(null);
  const [audioUrl, setAudioUrl] = useState<string | null>(null);
  const [status, setStatus] = useState<Status>({ kind: "idle" });
  const [result, setResult] = useState<WhisperOutput | null>(null);
  const [model, setModel] = useState(MODELS[1].id);
  const [language, setLanguage] = useState("italian");
  const [task, setTask] = useState<"transcribe" | "translate">("transcribe");
  const [copied, setCopied] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const [segmentProgress, setSegmentProgress] = useState<{
    current: number;
    total: number;
    totalAudioSec: number;
    /** Barra a tempo indeterminato (niente aggiornamenti intermedi dal worker). */
    indeterminate?: boolean;
  } | null>(null);

  const workerRef = useRef<Worker | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const activeLineRef = useRef<HTMLLIElement | null>(null);
  const [audioTime, setAudioTime] = useState(0);
  /** Evita che eventi tardivi di download modello sovrascrivano “trascrizione in corso”. */
  const transcriptionLockRef = useRef(false);
  const modelFilesRef = useRef<Map<string, { loaded: number; total: number }>>(
    new Map(),
  );

  // Initialize worker once
  useEffect(() => {
    const worker = new Worker(
      new URL("../lib/transcriber.worker.ts", import.meta.url),
      { type: "module" },
    );
    workerRef.current = worker;

    const onWorkerError = () => {
      transcriptionLockRef.current = false;
      setStatus({
        kind: "error",
        message:
          "Errore nel worker di trascrizione. Ricarica la pagina e riprova.",
      });
    };
    worker.addEventListener("error", onWorkerError);

    worker.addEventListener("message", (ev: MessageEvent) => {
      const msg = ev.data as
        | { type: "model-progress"; data: Record<string, unknown> }
        | { type: "model-ready"; model: string; device?: string }
        | {
            type: "transcribe-start";
            totalSegments: number;
            totalAudioSec: number;
            /** Trascrizione in un’unica passata (merge ufficiale Whisper, niente join manuale). */
            unified?: boolean;
          }
        | {
            type: "segment-progress";
            segmentIndex: number;
            totalSegments: number;
            timeFromSec: number;
            timeToSec: number;
          }
        | {
            type: "partial";
            text: string;
            chunks: ChunkWithTs[];
            segmentIndex: number;
            totalSegments: number;
          }
        | { type: "result"; output: WhisperOutput; elapsedMs: number }
        | { type: "error"; message: string };

      if (msg.type === "model-progress") {
        if (transcriptionLockRef.current) return;
        const d = msg.data as {
          status?: string;
          file?: string;
          loaded?: number;
          total?: number;
        };
        if (d.status === "progress" && d.file && d.total) {
          modelFilesRef.current.set(d.file, {
            loaded: d.loaded ?? 0,
            total: d.total,
          });
          let loaded = 0;
          let total = 0;
          modelFilesRef.current.forEach((v) => {
            loaded += v.loaded;
            total += v.total;
          });
          setStatus({ kind: "loading-model", loaded, total, file: d.file });
        }
      } else if (msg.type === "transcribe-start") {
        transcriptionLockRef.current = true;
        setStatus({ kind: "transcribing" });
        setSegmentProgress({
          current: 0,
          total: msg.totalSegments,
          totalAudioSec: msg.totalAudioSec,
          indeterminate: msg.unified === true,
        });
      } else if (msg.type === "segment-progress") {
        setSegmentProgress((sp) => ({
          current: msg.segmentIndex,
          total: msg.totalSegments,
          totalAudioSec: sp?.totalAudioSec ?? 0,
        }));
      } else if (msg.type === "partial") {
        setResult({ text: msg.text, chunks: msg.chunks });
        setSegmentProgress((sp) => ({
          current: msg.segmentIndex,
          total: msg.totalSegments,
          totalAudioSec: sp?.totalAudioSec ?? 0,
        }));
      } else if (msg.type === "result") {
        transcriptionLockRef.current = false;
        setSegmentProgress(null);
        const out = msg.output;
        const t = out.text?.trim() ?? "";
        if (!t) {
          setResult({
            text: "Nessun parlato riconosciuto. Controlla volume, rumore di fondo, oppure prova “Rilevamento automatico” nella lingua o il modello Tiny.",
          });
        } else {
          setResult(out);
        }
        setStatus({ kind: "done", elapsedSec: msg.elapsedMs / 1000 });
      } else if (msg.type === "error") {
        transcriptionLockRef.current = false;
        setSegmentProgress(null);
        setStatus({ kind: "error", message: msg.message });
      }
    });

    return () => {
      worker.removeEventListener("error", onWorkerError);
      worker.terminate();
      workerRef.current = null;
    };
  }, []);

  // Revoke audio object URL on change
  useEffect(() => {
    return () => {
      if (audioUrl) URL.revokeObjectURL(audioUrl);
    };
  }, [audioUrl]);

  const handleFile = useCallback((f: File | null) => {
    if (!f) return;
    if (!f.type.startsWith("audio/") && !/\.(mp3|wav|m4a|ogg|flac|webm|aac|opus)$/i.test(f.name)) {
      setStatus({
        kind: "error",
        message: "Il file selezionato non sembra essere audio.",
      });
      return;
    }
    setFile(f);
    setResult(null);
    setStatus({ kind: "idle" });
    if (audioUrl) URL.revokeObjectURL(audioUrl);
    setAudioUrl(URL.createObjectURL(f));
  }, [audioUrl]);

  const onInputChange = (e: ChangeEvent<HTMLInputElement>) => {
    handleFile(e.target.files?.[0] ?? null);
    e.target.value = "";
  };

  const onDrop = (e: DragEvent<HTMLLabelElement>) => {
    e.preventDefault();
    setDragOver(false);
    const f = e.dataTransfer.files?.[0];
    if (f) handleFile(f);
  };

  const start = async () => {
    if (!file || !workerRef.current) return;
    setResult(null);
    setSegmentProgress(null);
    modelFilesRef.current.clear();
    setStatus({ kind: "decoding" });
    try {
      const { samples } = await decodeAudioFile(file);
      workerRef.current.postMessage(
        {
          type: "transcribe",
          audio: samples,
          model,
          language: language || undefined,
          task,
        },
        [samples.buffer],
      );
    } catch (err) {
      transcriptionLockRef.current = false;
      setSegmentProgress(null);
      setStatus({
        kind: "error",
        message:
          err instanceof Error
            ? err.message
            : "Errore durante la decodifica audio.",
      });
    }
  };

  const reset = () => {
    transcriptionLockRef.current = false;
    setSegmentProgress(null);
    setFile(null);
    if (audioUrl) URL.revokeObjectURL(audioUrl);
    setAudioUrl(null);
    setResult(null);
    setStatus({ kind: "idle" });
  };

  const text = result?.text?.trim() ?? "";

  const copyText = async () => {
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      /* ignore */
    }
  };

  const downloadTxt = () => {
    if (!text) return;
    const base = file?.name.replace(/\.[^.]+$/, "") || "trascrizione";
    const blob = new Blob([text], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${base}.txt`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const downloadSrt = () => {
    if (!result?.chunks?.length) return;
    const base = file?.name.replace(/\.[^.]+$/, "") || "trascrizione";
    const srt = result.chunks
      .map((c, i) => {
        const [start, end] = c.timestamp;
        const endSafe = end ?? start + 2;
        return `${i + 1}\n${toSrtTs(start)} --> ${toSrtTs(endSafe)}\n${c.text.trim()}\n`;
      })
      .join("\n");
    const blob = new Blob([srt], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${base}.srt`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const downloadPdf = async () => {
    if (!text) return;
    const base = file?.name.replace(/\.[^.]+$/, "") || "trascrizione";
    const { jsPDF } = await import("jspdf");
    const doc = new jsPDF({ unit: "pt", format: "a4" });

    const pageWidth = doc.internal.pageSize.getWidth();
    const pageHeight = doc.internal.pageSize.getHeight();
    const margin = 48;
    const maxWidth = pageWidth - margin * 2;
    let y = margin;

    const addPageIfNeeded = (needed: number) => {
      if (y + needed > pageHeight - margin) {
        doc.addPage();
        y = margin;
      }
    };

    doc.setFont("helvetica", "bold");
    doc.setFontSize(18);
    doc.text("Trascrizione", margin, y);
    y += 22;

    doc.setFont("helvetica", "normal");
    doc.setFontSize(10);
    doc.setTextColor(110);
    const langLabel =
      LANGUAGES.find((l) => l.id === language)?.label ?? "Automatica";
    const modelLabel = MODELS.find((m) => m.id === model)?.label ?? model;
    const metaLines = [
      `File: ${file?.name ?? "—"}`,
      `Modello: ${modelLabel} · Lingua: ${langLabel} · Attività: ${
        task === "translate" ? "Traduzione in inglese" : "Trascrizione"
      }`,
      `Data: ${new Date().toLocaleString("it-IT")}`,
    ];
    for (const line of metaLines) {
      doc.text(line, margin, y);
      y += 14;
    }

    y += 6;
    doc.setDrawColor(220);
    doc.line(margin, y, pageWidth - margin, y);
    y += 18;

    doc.setTextColor(20);
    doc.setFontSize(11);

    const lineHeight = 16;

    if (result?.chunks?.length) {
      for (const c of result.chunks) {
        const ts = formatDuration(c.timestamp[0]);
        const bodyLines = doc.splitTextToSize(
          c.text.trim(),
          maxWidth - 56,
        ) as string[];
        const blockHeight = bodyLines.length * lineHeight;
        addPageIfNeeded(blockHeight + 4);

        doc.setFont("helvetica", "bold");
        doc.setTextColor(120);
        doc.text(ts, margin, y);

        doc.setFont("helvetica", "normal");
        doc.setTextColor(20);
        doc.text(bodyLines, margin + 56, y);

        y += blockHeight + 4;
      }
    } else {
      const lines = doc.splitTextToSize(text, maxWidth) as string[];
      for (const line of lines) {
        addPageIfNeeded(lineHeight);
        doc.text(line, margin, y);
        y += lineHeight;
      }
    }

    const pageCount = doc.getNumberOfPages();
    for (let i = 1; i <= pageCount; i++) {
      doc.setPage(i);
      doc.setFont("helvetica", "normal");
      doc.setFontSize(9);
      doc.setTextColor(150);
      doc.text(
        `${i} / ${pageCount}`,
        pageWidth - margin,
        pageHeight - 20,
        { align: "right" },
      );
    }

    doc.save(`${base}.pdf`);
  };

  const progressPct = useMemo(() => {
    if (status.kind !== "loading-model" || !status.total) return 0;
    return Math.min(100, Math.round((status.loaded / status.total) * 100));
  }, [status]);

  const activeChunkIndex = useMemo(
    () => findActiveChunkIndex(result?.chunks, audioTime),
    [result?.chunks, audioTime],
  );

  useEffect(() => {
    if (activeChunkIndex < 0) return;
    activeLineRef.current?.scrollIntoView({
      block: "nearest",
      behavior: "smooth",
    });
  }, [activeChunkIndex]);

  const isBusy =
    status.kind === "decoding" ||
    status.kind === "loading-model" ||
    status.kind === "transcribing";

  return (
    <div className="w-full max-w-3xl mx-auto flex flex-col gap-6">
      <header className="flex flex-col items-center gap-2 text-center">
        <div className="inline-flex items-center gap-2 rounded-full bg-indigo-50 dark:bg-indigo-950/50 px-3 py-1 text-xs font-medium text-indigo-700 dark:text-indigo-300">
          <span className="h-2 w-2 rounded-full bg-indigo-500" />
          100% locale · nessun upload al server
        </div>
        <h1 className="text-3xl sm:text-4xl font-semibold tracking-tight text-zinc-900 dark:text-zinc-50">
          Trascrizione audio
        </h1>
        <p className="text-zinc-600 dark:text-zinc-400 max-w-xl">
          Importa un file audio: Whisper viene eseguito direttamente nel tuo
          browser. Il file non lascia mai il tuo dispositivo.
        </p>
      </header>

      {/* Dropzone */}
      <label
        htmlFor="audio-input"
        onDragOver={(e) => {
          e.preventDefault();
          setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={onDrop}
        className={`group relative flex flex-col items-center justify-center gap-3 rounded-2xl border-2 border-dashed px-6 py-10 cursor-pointer transition-colors ${
          dragOver
            ? "border-indigo-500 bg-indigo-50/60 dark:bg-indigo-950/40"
            : "border-zinc-300 dark:border-zinc-700 hover:border-indigo-400 hover:bg-zinc-50 dark:hover:bg-zinc-900/50"
        }`}
      >
        <input
          id="audio-input"
          type="file"
          accept="audio/*,.mp3,.wav,.m4a,.ogg,.flac,.webm,.aac,.opus"
          className="sr-only"
          onChange={onInputChange}
        />
        <div className="flex h-12 w-12 items-center justify-center rounded-full bg-zinc-100 dark:bg-zinc-800 text-zinc-600 dark:text-zinc-300">
          <svg
            width="22"
            height="22"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
            strokeLinecap="round"
            strokeLinejoin="round"
          >
            <path d="M12 3v12" />
            <path d="m7 8 5-5 5 5" />
            <path d="M5 21h14" />
          </svg>
        </div>
        {file ? (
          <div className="text-center">
            <div className="font-medium text-zinc-900 dark:text-zinc-100">
              {file.name}
            </div>
            <div className="text-xs text-zinc-500 dark:text-zinc-400">
              {formatBytes(file.size)} · clicca o trascina per cambiare
            </div>
          </div>
        ) : (
          <div className="text-center">
            <div className="font-medium text-zinc-900 dark:text-zinc-100">
              Trascina un file audio qui
            </div>
            <div className="text-xs text-zinc-500 dark:text-zinc-400">
              oppure clicca per selezionarlo · mp3, wav, m4a, ogg, flac, webm…
            </div>
          </div>
        )}
      </label>

      {audioUrl ? (
        <audio
          ref={audioRef}
          src={audioUrl}
          controls
          className="w-full rounded-lg"
          onTimeUpdate={(e) => setAudioTime(e.currentTarget.currentTime)}
          onSeeking={(e) => setAudioTime(e.currentTarget.currentTime)}
          onPlay={(e) => setAudioTime(e.currentTarget.currentTime)}
        />
      ) : null}

      {/* Options */}
      <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
        <SelectField
          label="Modello"
          value={model}
          onChange={(v) => setModel(v)}
          disabled={isBusy}
          options={MODELS.map((m) => ({ value: m.id, label: m.label }))}
        />
        <SelectField
          label="Lingua"
          value={language}
          onChange={(v) => setLanguage(v)}
          disabled={isBusy}
          options={LANGUAGES.map((l) => ({ value: l.id, label: l.label }))}
        />
        <SelectField
          label="Attività"
          value={task}
          onChange={(v) => setTask(v as "transcribe" | "translate")}
          disabled={isBusy}
          options={[
            { value: "transcribe", label: "Trascrivi (stessa lingua)" },
            { value: "translate", label: "Traduci in inglese" },
          ]}
        />
      </div>

      {/* Action */}
      <div className="flex flex-col sm:flex-row gap-2">
        <button
          type="button"
          onClick={start}
          disabled={!file || isBusy}
          className="inline-flex items-center justify-center gap-2 rounded-full bg-indigo-600 px-5 py-3 text-sm font-medium text-white shadow-sm hover:bg-indigo-700 disabled:cursor-not-allowed disabled:bg-zinc-300 dark:disabled:bg-zinc-700"
        >
          {isBusy ? (
            <>
              <Spinner />
              {status.kind === "decoding" && "Decodifica audio…"}
              {status.kind === "loading-model" && "Caricamento modello…"}
              {status.kind === "transcribing" && "Trascrizione in corso…"}
            </>
          ) : (
            <>
              <svg
                width="16"
                height="16"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2"
                strokeLinecap="round"
                strokeLinejoin="round"
              >
                <polygon points="5 3 19 12 5 21 5 3" />
              </svg>
              Avvia trascrizione
            </>
          )}
        </button>
        {(file || result) && !isBusy ? (
          <button
            type="button"
            onClick={reset}
            className="inline-flex items-center justify-center gap-2 rounded-full border border-zinc-200 dark:border-zinc-700 px-5 py-3 text-sm font-medium text-zinc-700 dark:text-zinc-200 hover:bg-zinc-50 dark:hover:bg-zinc-800"
          >
            Reset
          </button>
        ) : null}
      </div>

      {status.kind === "transcribing" && segmentProgress ? (
        <div className="rounded-lg border border-zinc-200 dark:border-zinc-800 bg-zinc-50/80 dark:bg-zinc-900/40 px-4 py-3 space-y-2">
          <div className="flex flex-wrap justify-between gap-2 text-xs text-zinc-600 dark:text-zinc-400">
            <span className="font-medium text-zinc-800 dark:text-zinc-200">
              {segmentProgress.indeterminate
                ? "Trascrizione unificata (Whisper con sovrapposizione)"
                : "Elaborazione a segmenti"}
            </span>
            <span>
              {segmentProgress.indeterminate ? (
                <>
                  ~{segmentProgress.total} passaggi audio ·{" "}
                  {formatDuration(segmentProgress.totalAudioSec)} totali
                </>
              ) : (
                <>
                  Parte {segmentProgress.current} / {segmentProgress.total} ·
                  durata audio {formatDuration(segmentProgress.totalAudioSec)}
                </>
              )}
            </span>
          </div>
          <div className="h-2 w-full overflow-hidden rounded-full bg-zinc-200/80 dark:bg-zinc-800">
            {segmentProgress.indeterminate ? (
              <div className="h-full w-full animate-pulse bg-indigo-500" />
            ) : (
              <div
                className="h-full bg-indigo-500 transition-[width] duration-500"
                style={{
                  width: `${Math.min(100, (segmentProgress.current / Math.max(1, segmentProgress.total)) * 100)}%`,
                }}
              />
            )}
          </div>
          {segmentProgress.indeterminate ? (
            <p className="text-sm text-zinc-600 dark:text-zinc-400">
              Il testo non è più costruito unendo segmenti scollegati: la libreria
              fonde l’output con <strong>finestre da 30s</strong> e{" "}
              <strong>5s di sovrapposizione</strong>, come nelle tracce lunghe
              ufficiali, così si riducono ripetizioni e incoerenze sui bordi.
              Scegli la <strong>lingua giusta</strong> (o automatico) e, se
              servono frasi più pulite, prova il modello <strong>Base</strong> o{" "}
              <strong>Small</strong>. Al termine il testo compare tutto sotto: non
              chiudere la scheda.
            </p>
          ) : (
            <p className="text-sm text-zinc-600 dark:text-zinc-400">
              Con <strong>WebGPU</strong> (se disponibile) le tracce lunghe sono
              molto più rapide; altrimenti si usa WebAssembly (più lento). Il
              testo compare sotto man mano che ogni parte finisce: non chiudere
              la scheda.
            </p>
          )}
        </div>
      ) : status.kind === "transcribing" ? (
        <p className="text-sm text-zinc-600 dark:text-zinc-400 rounded-lg border border-zinc-200 dark:border-zinc-800 bg-zinc-50/80 dark:bg-zinc-900/40 px-4 py-3">
          Avvio trascrizione…
        </p>
      ) : null}

      {/* Status / progress */}
      {status.kind === "loading-model" ? (
        <div className="rounded-xl border border-zinc-200 dark:border-zinc-800 p-4">
          <div className="flex justify-between text-xs text-zinc-600 dark:text-zinc-400 mb-2">
            <span>
              Scaricamento modello ({progressPct}%){" "}
              {status.file ? `· ${status.file}` : null}
            </span>
            <span>
              {formatBytes(status.loaded)} / {formatBytes(status.total)}
            </span>
          </div>
          <div className="h-2 w-full overflow-hidden rounded-full bg-zinc-100 dark:bg-zinc-800">
            <div
              className="h-full bg-indigo-500 transition-[width] duration-300"
              style={{ width: `${progressPct}%` }}
            />
          </div>
          <p className="mt-2 text-xs text-zinc-500 dark:text-zinc-400">
            Il modello viene scaricato una sola volta e memorizzato nella cache
            del browser.
          </p>
        </div>
      ) : null}

      {status.kind === "error" ? (
        <div className="rounded-xl border border-red-200 dark:border-red-900/60 bg-red-50 dark:bg-red-950/40 p-4 text-sm text-red-700 dark:text-red-300">
          {status.message}
        </div>
      ) : null}

      {/* Result */}
      {result ? (
        <section className="rounded-2xl border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-900 overflow-hidden">
          <div className="flex items-center justify-between border-b border-zinc-100 dark:border-zinc-800 px-4 py-3">
            <div className="text-sm font-medium text-zinc-800 dark:text-zinc-100 flex flex-wrap items-center gap-2">
              <span>Trascrizione</span>
              {status.kind === "transcribing" ? (
                <span className="inline-flex items-center gap-1 rounded-full bg-indigo-100 dark:bg-indigo-900/50 px-2 py-0.5 text-xs font-medium text-indigo-700 dark:text-indigo-300">
                  In aggiornamento
                </span>
              ) : null}
              {status.kind === "done" ? (
                <span className="text-xs font-normal text-zinc-500 dark:text-zinc-400">
                  {formatDuration(status.elapsedSec)}
                </span>
              ) : null}
            </div>
            <div className="flex gap-2">
              <button
                type="button"
                onClick={copyText}
                className="inline-flex items-center gap-1 rounded-md border border-zinc-200 dark:border-zinc-700 px-2.5 py-1.5 text-xs font-medium text-zinc-700 dark:text-zinc-200 hover:bg-zinc-50 dark:hover:bg-zinc-800"
              >
                {copied ? "Copiato!" : "Copia"}
              </button>
              <button
                type="button"
                onClick={downloadTxt}
                className="inline-flex items-center gap-1 rounded-md border border-zinc-200 dark:border-zinc-700 px-2.5 py-1.5 text-xs font-medium text-zinc-700 dark:text-zinc-200 hover:bg-zinc-50 dark:hover:bg-zinc-800"
              >
                .txt
              </button>
              <button
                type="button"
                onClick={downloadPdf}
                className="inline-flex items-center gap-1 rounded-md border border-zinc-200 dark:border-zinc-700 px-2.5 py-1.5 text-xs font-medium text-zinc-700 dark:text-zinc-200 hover:bg-zinc-50 dark:hover:bg-zinc-800"
              >
                .pdf
              </button>
              {result.chunks?.length ? (
                <button
                  type="button"
                  onClick={downloadSrt}
                  className="inline-flex items-center gap-1 rounded-md border border-zinc-200 dark:border-zinc-700 px-2.5 py-1.5 text-xs font-medium text-zinc-700 dark:text-zinc-200 hover:bg-zinc-50 dark:hover:bg-zinc-800"
                >
                  .srt
                </button>
              ) : null}
            </div>
          </div>
          <div className="p-4 max-h-[50vh] overflow-auto">
            {result.chunks?.length ? (
              <div className="space-y-2">
                {audioUrl ? (
                  <p className="text-xs text-zinc-500 dark:text-zinc-400">
                    Durante la riproduzione, la riga in evidenza segue l’istante
                    corrente del player sopra.
                  </p>
                ) : null}
                <ul className="space-y-2">
                  {result.chunks.map((c, i) => {
                    const active = i === activeChunkIndex;
                    return (
                      <li
                        key={i}
                        ref={active ? activeLineRef : undefined}
                        className={`flex gap-3 text-sm leading-relaxed rounded-lg px-2 -mx-2 py-1.5 transition-colors ${
                          active
                            ? "bg-indigo-50 dark:bg-indigo-950/50 ring-1 ring-indigo-200 dark:ring-indigo-800"
                            : ""
                        }`}
                      >
                        <span className="shrink-0 font-mono text-xs text-zinc-400 dark:text-zinc-500 w-20 pt-0.5">
                          {formatDuration(c.timestamp[0])}
                        </span>
                        <span className="text-zinc-800 dark:text-zinc-100">
                          {c.text.trim()}
                        </span>
                      </li>
                    );
                  })}
                </ul>
              </div>
            ) : (
              <p className="whitespace-pre-wrap text-sm leading-relaxed text-zinc-800 dark:text-zinc-100">
                {text}
              </p>
            )}
          </div>
        </section>
      ) : null}
    </div>
  );
}

function SelectField({
  label,
  value,
  onChange,
  options,
  disabled,
}: {
  label: string;
  value: string;
  onChange: (v: string) => void;
  options: { value: string; label: string }[];
  disabled?: boolean;
}) {
  return (
    <label className="flex flex-col gap-1 text-sm">
      <span className="text-xs font-medium text-zinc-500 dark:text-zinc-400">
        {label}
      </span>
      <select
        value={value}
        onChange={(e) => onChange(e.target.value)}
        disabled={disabled}
        className="rounded-lg border border-zinc-200 dark:border-zinc-700 bg-white dark:bg-zinc-900 px-3 py-2 text-sm text-zinc-900 dark:text-zinc-100 focus:outline-none focus:ring-2 focus:ring-indigo-500 disabled:opacity-60"
      >
        {options.map((o) => (
          <option key={o.value} value={o.value}>
            {o.label}
          </option>
        ))}
      </select>
    </label>
  );
}

function Spinner() {
  return (
    <svg
      className="h-4 w-4 animate-spin"
      viewBox="0 0 24 24"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
    >
      <circle
        className="opacity-25"
        cx="12"
        cy="12"
        r="10"
        stroke="currentColor"
        strokeWidth="4"
      />
      <path
        className="opacity-75"
        fill="currentColor"
        d="M4 12a8 8 0 018-8v4a4 4 0 00-4 4H4z"
      />
    </svg>
  );
}

/** Indice del chunk il cui intervallo `[t0, t1)` contiene `t` (ultimo chunk chiuso a destra su `t1`). */
function findActiveChunkIndex(
  chunks: ChunkWithTs[] | undefined,
  t: number,
): number {
  if (!chunks?.length) return -1;
  for (let i = 0; i < chunks.length; i++) {
    const t0 = chunks[i].timestamp[0];
    const t1 = chunks[i].timestamp[1] ?? t0;
    if (i < chunks.length - 1) {
      if (t >= t0 && t < t1) return i;
    } else if (t >= t0 && t <= t1) {
      return i;
    }
  }
  return -1;
}

function toSrtTs(sec: number): string {
  const s = Math.max(0, sec);
  const hours = Math.floor(s / 3600);
  const minutes = Math.floor((s % 3600) / 60);
  const seconds = Math.floor(s % 60);
  const ms = Math.floor((s - Math.floor(s)) * 1000);
  const pad = (n: number, w = 2) => String(n).padStart(w, "0");
  return `${pad(hours)}:${pad(minutes)}:${pad(seconds)},${pad(ms, 3)}`;
}
