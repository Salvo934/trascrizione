# Trascrizione audio (frontend-only)

Web app Next.js che trascrive file audio direttamente nel browser usando
Whisper via [`@huggingface/transformers`](https://huggingface.co/docs/transformers.js).
Nessun backend: il file audio non lascia mai il tuo dispositivo.

## Caratteristiche

- Import di qualsiasi file audio (mp3, wav, m4a, ogg, flac, webm, aac, opus…)
- Trascrizione 100% client-side con Whisper (tiny / base / small)
- Rilevamento automatico della lingua oppure selezione manuale
- Modalità "trascrivi" oppure "traduci in inglese"
- Progress del download del modello (cache persistente nel browser)
- Esecuzione in un **Web Worker**: UI sempre reattiva
- Export della trascrizione in `.txt` o `.srt` (con timestamp)
- Copia rapida negli appunti, player audio integrato

## Avvio

```bash
npm install
npm run dev
```

Apri [http://localhost:3000](http://localhost:3000).

## Build di produzione

```bash
npm run build
npm start
```

## Note

- Al primo utilizzo viene scaricato il modello Whisper scelto (tiny ≈ 40 MB,
  base ≈ 80 MB, small ≈ 250 MB). Il modello viene poi memorizzato nella cache
  del browser.
- Il tempo di trascrizione dipende da lunghezza dell'audio, modello scelto e
  CPU del dispositivo. Il modello `base` è un buon compromesso.
- L'app funziona offline dopo il primo download del modello.
