import Transcriber from "@/components/Transcriber";

export default function Home() {
  return (
    <div className="flex flex-col flex-1 bg-gradient-to-b from-zinc-50 to-white dark:from-zinc-950 dark:to-black">
      <main className="flex flex-1 w-full px-4 sm:px-6 py-10 sm:py-16">
        <Transcriber />
      </main>
      <footer className="text-center text-xs text-zinc-500 dark:text-zinc-500 py-6">
        Powered by Whisper · @huggingface/transformers · 100% client-side
      </footer>
    </div>
  );
}
