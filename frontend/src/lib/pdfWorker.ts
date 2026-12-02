import { pdfjs } from 'react-pdf';

let initialized = false;

/**
 * Configure pdf.js worker from Vite's local bundled pdfjs-dist asset so PDF
 * rendering works offline at Rs. 0 with zero external CDN requests.
 */
export function ensurePdfWorker(): void {
  if (initialized) return;
  pdfjs.GlobalWorkerOptions.workerSrc = new URL(
    'pdfjs-dist/build/pdf.worker.min.mjs',
    import.meta.url,
  ).toString();
  initialized = true;
}

ensurePdfWorker();
