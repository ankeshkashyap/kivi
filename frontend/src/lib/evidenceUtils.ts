import type { DocumentChunkResponse } from '../types/api';

export interface NormalizedBBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export type ContentBlock =
  | { kind: 'text'; text: string }
  | { kind: 'table'; headers: string[]; rows: string[][] };

export type DocumentFormat = 'pdf' | 'pptx' | 'docx' | 'text';

const REGEX_ESCAPE_RE = /[.*+?^${}()|[\]\\]/g;
const SEPARATOR_ROW_RE = /^[\s|:-]+$/;

function escapeRegExp(value: string): string {
  return value.replace(REGEX_ESCAPE_RE, '\\$&');
}

function escapeHtml(value: string): string {
  return value
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');
}

function clampPct(val: number): number {
  if (!Number.isFinite(val)) return 0;
  return Math.max(0, Math.min(100, val));
}

function toNormalizedBox(
  raw: unknown,
  pageWidth: number | null,
  pageHeight: number | null,
): NormalizedBBox | null {
  let x0: number;
  let y0: number;
  let w: number;
  let h: number;

  if (Array.isArray(raw) && raw.length >= 4) {
    const nums = raw.slice(0, 4).map(Number);
    if (nums.some((n) => !Number.isFinite(n))) return null;
    x0 = nums[0];
    y0 = nums[1];
    w = nums[2] - nums[0];
    h = nums[3] - nums[1];
  } else if (raw && typeof raw === 'object') {
    const obj = raw as Record<string, unknown>;
    if (
      typeof obj.x === 'number' &&
      typeof obj.y === 'number' &&
      typeof obj.width === 'number' &&
      typeof obj.height === 'number'
    ) {
      x0 = obj.x;
      y0 = obj.y;
      w = obj.width;
      h = obj.height;
    } else if (
      typeof obj.left === 'number' &&
      typeof obj.top === 'number' &&
      typeof obj.width === 'number' &&
      typeof obj.height === 'number'
    ) {
      x0 = obj.left;
      y0 = obj.top;
      w = obj.width;
      h = obj.height;
    } else if (
      typeof obj.x0 === 'number' &&
      typeof obj.y0 === 'number' &&
      typeof obj.x1 === 'number' &&
      typeof obj.y1 === 'number'
    ) {
      x0 = obj.x0;
      y0 = obj.y0;
      w = obj.x1 - obj.x0;
      h = obj.y1 - obj.y0;
    } else {
      return null;
    }
  } else {
    return null;
  }

  if (w <= 0 || h <= 0) return null;

  const isNormalized = x0 <= 1 && y0 <= 1 && x0 + w <= 1.05 && y0 + h <= 1.05;
  if (isNormalized) {
    return {
      x: clampPct(x0 * 100),
      y: clampPct(y0 * 100),
      width: clampPct(w * 100),
      height: clampPct(h * 100),
    };
  }

  if (pageWidth && pageWidth > 0 && pageHeight && pageHeight > 0) {
    return {
      x: clampPct((x0 / pageWidth) * 100),
      y: clampPct((y0 / pageHeight) * 100),
      width: clampPct((w / pageWidth) * 100),
      height: clampPct((h / pageHeight) * 100),
    };
  }

  return null;
}

export function extractNormalizedBBoxes(
  chunk: DocumentChunkResponse | null,
  activePage: number,
): NormalizedBBox[] {
  if (!chunk?.metadata_json) return [];
  const meta = chunk.metadata_json;

  if (chunk.page_number !== null && chunk.page_number !== activePage) {
    return [];
  }

  const pageWidth =
    typeof meta.page_width === 'number' ? meta.page_width : null;
  const pageHeight =
    typeof meta.page_height === 'number' ? meta.page_height : null;

  const candidates: unknown[] = [];
  for (const key of ['bboxes', 'coordinates', 'rects']) {
    const val = meta[key];
    if (Array.isArray(val)) {
      candidates.push(...val);
    }
  }
  for (const key of ['bbox', 'bounding_box']) {
    const val = meta[key];
    if (val !== undefined && val !== null) {
      candidates.push(val);
    }
  }

  const boxes: NormalizedBBox[] = [];
  for (const item of candidates) {
    const box = toNormalizedBox(item, pageWidth, pageHeight);
    if (box) boxes.push(box);
  }
  return boxes;
}

export function buildHighlightRegex(quote: string): RegExp | null {
  const cleaned = quote.replace(/\s+/g, ' ').trim();
  if (!cleaned) return null;

  const tokens: string[] = [];
  if (cleaned.length >= 6 && cleaned.length <= 120) {
    tokens.push(cleaned);
  }

  const words = cleaned
    .split(/\s+/)
    .map((w) => w.replace(/^[.,;:!?()"'`]+|[.,;:!?()"'`]+$/g, ''))
    .filter((w) => w.length >= 4);

  // Add 3-word phrases for accurate multi-word matching across PDF text items
  for (let i = 0; i <= words.length - 3 && tokens.length < 14; i += 2) {
    tokens.push(`${words[i]} ${words[i + 1]} ${words[i + 2]}`);
  }

  // Fallback to distinctive individual words when quote is short or fragmented across lines
  for (const word of words) {
    if (tokens.length >= 18) break;
    if (word.length >= 5 && !tokens.includes(word)) {
      tokens.push(word);
    }
  }

  if (tokens.length === 0) return null;

  const sorted = [...new Set(tokens)].sort((a, b) => b.length - a.length);
  const pattern = sorted.map((t) => escapeRegExp(t).replace(/\\ /g, '\\s+')).join('|');
  try {
    return new RegExp(`(${pattern})`, 'gi');
  } catch {
    return null;
  }
}

export function highlightPdfTextItem(str: string, regex: RegExp | null): string {
  if (!regex || !str) {
    return escapeHtml(str);
  }

  regex.lastIndex = 0;
  let lastIdx = 0;
  let result = '';
  let matched = false;

  for (const match of str.matchAll(regex)) {
    const start = match.index ?? 0;
    const text = match[0];
    if (!text) continue;
    matched = true;
    if (start > lastIdx) {
      result += escapeHtml(str.slice(lastIdx, start));
    }
    result += `<mark class="kivi-pdf-mark">${escapeHtml(text)}</mark>`;
    lastIdx = start + text.length;
  }

  if (!matched) {
    return escapeHtml(str);
  }
  if (lastIdx < str.length) {
    result += escapeHtml(str.slice(lastIdx));
  }
  return result;
}

function splitPipeRow(line: string): string[] {
  const trimmed = line.trim().replace(/^\|/, '').replace(/\|$/, '');
  return trimmed.split('|').map((cell) => cell.trim());
}

export function parseContentBlocks(content: string): ContentBlock[] {
  const lines = content.replace(/\r\n/g, '\n').split('\n');
  const blocks: ContentBlock[] = [];
  let textBuffer: string[] = [];

  const flushText = () => {
    const joined = textBuffer.join('\n').trim();
    if (joined) {
      blocks.push({ kind: 'text', text: joined });
    }
    textBuffer = [];
  };

  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (line.includes('|')) {
      const tableLines: string[] = [];
      let j = i;
      while (j < lines.length && lines[j].includes('|')) {
        tableLines.push(lines[j]);
        j += 1;
      }

      const nonSepRows = tableLines.filter((l) => !SEPARATOR_ROW_RE.test(l));
      if (nonSepRows.length >= 2) {
        const parsedRows = nonSepRows.map(splitPipeRow);
        const colCount = parsedRows[0].length;
        if (colCount >= 2 && parsedRows.every((r) => r.length >= 2)) {
          flushText();
          const maxCols = Math.max(...parsedRows.map((r) => r.length));
          const normalized = parsedRows.map((r) => {
            const copy = [...r];
            while (copy.length < maxCols) copy.push('');
            return copy;
          });
          blocks.push({
            kind: 'table',
            headers: normalized[0],
            rows: normalized.slice(1),
          });
          i = j;
          continue;
        }
      }
    }

    textBuffer.push(line);
    i += 1;
  }

  flushText();
  return blocks;
}

export function getDocumentFormat(
  title: string,
  chunks: DocumentChunkResponse[],
): DocumentFormat {
  const lower = title.trim().toLowerCase();
  if (lower.endsWith('.pdf')) return 'pdf';
  if (lower.endsWith('.pptx')) return 'pptx';
  if (lower.endsWith('.docx')) return 'docx';
  if (lower.endsWith('.txt') || lower.endsWith('.md')) return 'text';

  const sourceType = chunks[0]?.metadata_json?.source_type;
  if (sourceType === 'pdf') return 'pdf';
  if (sourceType === 'pptx') return 'pptx';
  if (sourceType === 'docx') return 'docx';
  if (sourceType === 'txt' || sourceType === 'md') return 'text';
  return lower.includes('.') ? 'text' : 'pdf';
}
