import {
  DatasetPipelineOptions,
  DatasetRow,
  FlaggedRow,
  PreparedDatasetResult,
} from '../types/factory';

function mulberry32(seed: number) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function normalizeText(value: string, normalizeLineEndings: boolean): string {
  const noBom = value.replace(/^\uFEFF/, '').replace(/\u0000/g, '');
  const endings = normalizeLineEndings ? noBom.replace(/\r\n?/g, '\n') : noBom;
  return endings.trim();
}

function normalizeFingerprint(str: string): string {
  return str
    .toLowerCase()
    .replace(/```[a-z]*\n?/g, '')
    .replace(/\s+/g, ' ')
    .trim();
}

function parseCsvRows(raw: string): Record<string, string>[] {
  const lines = raw.split(/\r\n?|\n/).filter((l) => l.trim().length > 0);
  if (lines.length < 2) return [];
  const parseLine = (line: string): string[] => {
    const out: string[] = [];
    let current = '';
    let inQuotes = false;
    for (let i = 0; i < line.length; i++) {
      const ch = line[i];
      if (ch === '"' && inQuotes && line[i + 1] === '"') {
        current += '"';
        i++;
      } else if (ch === '"') {
        inQuotes = !inQuotes;
      } else if (ch === ',' && !inQuotes) {
        out.push(current);
        current = '';
      } else {
        current += ch;
      }
    }
    out.push(current);
    return out;
  };

  const headers = parseLine(lines[0]).map((h) => h.trim().toLowerCase());
  return lines.slice(1).map((line) => {
    const cols = parseLine(line);
    const obj: Record<string, string> = {};
    headers.forEach((h, idx) => {
      obj[h] = cols[idx] ?? '';
    });
    return obj;
  });
}

function extractRecord(
  obj: Record<string, unknown>,
  defaultSystem: string,
  normalizeLineEndings: boolean
): Omit<DatasetRow, 'id'> | null {
  if (Array.isArray(obj.messages)) {
    const msgs = obj.messages as Array<{ role?: string; content?: string }>;
    const sys = msgs.find((m) => m.role === 'system')?.content ?? defaultSystem;
    const user = msgs.find((m) => m.role === 'user')?.content ?? '';
    const assistant = msgs.find((m) => m.role === 'assistant')?.content ?? '';
    return {
      system: normalizeText(String(sys), normalizeLineEndings),
      instruction: normalizeText(String(user), normalizeLineEndings),
      input: '',
      output: normalizeText(String(assistant), normalizeLineEndings),
      sourceSchema: 'chatml',
    };
  }

  if ('instruction' in obj || 'output' in obj || 'response' in obj) {
    return {
      system: defaultSystem,
      instruction: normalizeText(String(obj.instruction ?? ''), normalizeLineEndings),
      input: normalizeText(String(obj.input ?? ''), normalizeLineEndings),
      output: normalizeText(String(obj.output ?? obj.response ?? ''), normalizeLineEndings),
      sourceSchema: 'alpaca',
    };
  }

  if ('prompt' in obj || 'completion' in obj || 'code' in obj) {
    return {
      system: defaultSystem,
      instruction: normalizeText(String(obj.prompt ?? ''), normalizeLineEndings),
      input: '',
      output: normalizeText(String(obj.completion ?? obj.code ?? ''), normalizeLineEndings),
      sourceSchema: 'prompt_completion',
    };
  }

  return null;
}

export function estimateTokens(text: string): number {
  return Math.max(1, Math.ceil(text.length / 3.8));
}

export function toChatMLString(row: DatasetRow, fallbackSystem: string): string {
  const sys = row.system || fallbackSystem;
  const userContent = row.input ? `${row.instruction}\n\n${row.input}` : row.instruction;
  return [
    `<|im_start|>system\n${sys}<|im_end|>`,
    `<|im_start|>user\n${userContent}<|im_end|>`,
    `<|im_start|>assistant\n${row.output}<|im_end|>`,
  ].join('\n');
}

export function rowToChatMLObject(row: DatasetRow, fallbackSystem: string) {
  const sys = row.system || fallbackSystem;
  const userContent = row.input ? `${row.instruction}\n\n${row.input}` : row.instruction;
  return {
    messages: [
      { role: 'system', content: sys },
      { role: 'user', content: userContent },
      { role: 'assistant', content: row.output },
    ],
  };
}

export function serializeRowsToJsonl(rows: DatasetRow[], fallbackSystem: string): string {
  if (rows.length === 0) return '';
  return rows.map((r) => JSON.stringify(rowToChatMLObject(r, fallbackSystem))).join('\n') + '\n';
}

export function getPreparedTrainJsonl(result: PreparedDatasetResult, fallbackSystem: string): string {
  return serializeRowsToJsonl(result.trainRows, fallbackSystem);
}

export function getPreparedValJsonl(result: PreparedDatasetResult, fallbackSystem: string): string {
  return serializeRowsToJsonl(result.valRows, fallbackSystem);
}

export async function computeSha256Hex(text: string): Promise<string> {
  if (!text) return '';
  const data = new TextEncoder().encode(text);
  const digest = await globalThis.crypto.subtle.digest('SHA-256', data);
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('');
}

export function processRawDataset(
  rawText: string,
  fileFormat: 'jsonl' | 'json' | 'csv' | 'auto',
  options: DatasetPipelineOptions,
  isSampleFixture = false
): PreparedDatasetResult {
  const trimmed = rawText.trim();
  const flaggedRows: FlaggedRow[] = [];
  const schemaBreakdown: Record<string, number> = {};
  const parsed: Array<{ lineNumber: number; row: Omit<DatasetRow, 'id'> }> = [];

  if (!trimmed) {
    return {
      rawCount: 0,
      cleanedRows: [],
      removedDuplicates: 0,
      flaggedRows: [],
      trainRows: [],
      valRows: [],
      estimatedTrainTokens: 0,
      estimatedValTokens: 0,
      schemaBreakdown: {},
      isSampleFixture,
    };
  }

  const inferredFormat =
    fileFormat !== 'auto'
      ? fileFormat
      : trimmed.startsWith('[')
        ? 'json'
        : trimmed.includes('{')
          ? 'jsonl'
          : 'csv';

  let rawCount = 0;

  if (inferredFormat === 'json') {
    try {
      const parsedJson = JSON.parse(trimmed);
      const list = Array.isArray(parsedJson) ? parsedJson : [parsedJson];
      rawCount = list.length;
      list.forEach((entry, idx) => {
        if (!entry || typeof entry !== 'object') {
          flaggedRows.push({
            lineNumber: idx + 1,
            reason: 'Entry is not a JSON object',
            preview: String(entry).slice(0, 80),
          });
          return;
        }
        const rec = extractRecord(entry as Record<string, unknown>, options.systemPrompt, options.normalizeLineEndings);
        if (!rec) {
          flaggedRows.push({
            lineNumber: idx + 1,
            reason: 'Unrecognized schema (expected messages, instruction/output, or prompt/completion)',
            preview: JSON.stringify(entry).slice(0, 80),
          });
          return;
        }
        schemaBreakdown[rec.sourceSchema] = (schemaBreakdown[rec.sourceSchema] ?? 0) + 1;
        parsed.push({ lineNumber: idx + 1, row: rec });
      });
    } catch (err) {
      flaggedRows.push({
        lineNumber: 1,
        reason: `Invalid JSON array: ${(err as Error).message}`,
        preview: trimmed.slice(0, 80),
      });
    }
  } else if (inferredFormat === 'csv') {
    const records = parseCsvRows(trimmed);
    rawCount = records.length;
    records.forEach((entry, idx) => {
      const rec = extractRecord(entry, options.systemPrompt, options.normalizeLineEndings);
      if (!rec) {
        flaggedRows.push({
          lineNumber: idx + 2,
          reason: 'CSV missing instruction/output or prompt/completion columns',
          preview: JSON.stringify(entry).slice(0, 80),
        });
        return;
      }
      schemaBreakdown[rec.sourceSchema] = (schemaBreakdown[rec.sourceSchema] ?? 0) + 1;
      parsed.push({ lineNumber: idx + 2, row: rec });
    });
  } else {
    const lines = trimmed.split(/\r\n?|\n/);
    lines.forEach((line, idx) => {
      const cleanLine = line.trim();
      if (!cleanLine) return;
      rawCount += 1;
      try {
        const obj = JSON.parse(cleanLine);
        if (!obj || typeof obj !== 'object') {
          flaggedRows.push({
            lineNumber: idx + 1,
            reason: 'Line is not a JSON object',
            preview: cleanLine.slice(0, 80),
          });
          return;
        }
        const rec = extractRecord(obj as Record<string, unknown>, options.systemPrompt, options.normalizeLineEndings);
        if (!rec) {
          flaggedRows.push({
            lineNumber: idx + 1,
            reason: 'Unrecognized JSONL schema',
            preview: cleanLine.slice(0, 80),
          });
          return;
        }
        schemaBreakdown[rec.sourceSchema] = (schemaBreakdown[rec.sourceSchema] ?? 0) + 1;
        parsed.push({ lineNumber: idx + 1, row: rec });
      } catch (err) {
        flaggedRows.push({
          lineNumber: idx + 1,
          reason: `Malformed JSONL: ${(err as Error).message}`,
          preview: cleanLine.slice(0, 80),
        });
      }
    });
  }

  const exactSeen = new Set<string>();
  const normSeen = new Set<string>();
  let removedDuplicates = 0;
  const cleanedRows: DatasetRow[] = [];

  for (const item of parsed) {
    const { lineNumber, row } = item;
    const totalLen = row.instruction.length + row.input.length + row.output.length;

    if (options.stripEmpty && (!row.instruction || !row.output)) {
      flaggedRows.push({
        lineNumber,
        reason: 'Empty instruction or empty assistant output',
        preview: (row.instruction || row.output || '(empty)').slice(0, 80),
      });
      continue;
    }

    if (row.output.length < options.minOutputChars) {
      flaggedRows.push({
        lineNumber,
        reason: `Output shorter than ${options.minOutputChars} chars (${row.output.length})`,
        preview: row.output.slice(0, 80),
      });
      continue;
    }

    if (totalLen > options.maxTotalChars) {
      flaggedRows.push({
        lineNumber,
        reason: `Row exceeds ${options.maxTotalChars} chars (${totalLen})`,
        preview: row.instruction.slice(0, 80),
      });
      continue;
    }

    if (
      options.removeStubOutputs &&
      /^(todo|fixme|placeholder|not implemented|pass\b)/i.test(row.output.replace(/```[a-z]*\n?/i, '').trim())
    ) {
      flaggedRows.push({
        lineNumber,
        reason: 'Stub/placeholder output detected',
        preview: row.output.slice(0, 80),
      });
      continue;
    }

    if (options.requireCodeFenceOrDef) {
      const hasCodeSignal = /```|\bdef\s+\w+|\bclass\s+\w+|\breturn\b|\bimport\b|\bfor\s+\w+\s+in\b/.test(row.output);
      if (!hasCodeSignal) {
        flaggedRows.push({
          lineNumber,
          reason: 'Output lacks code block or Python construct',
          preview: row.output.slice(0, 80),
        });
        continue;
      }
    }

    const fenceCount = (row.output.match(/```/g) ?? []).length;
    if (fenceCount % 2 !== 0) {
      flaggedRows.push({
        lineNumber,
        reason: 'Unbalanced markdown code fences (``` count is odd)',
        preview: row.instruction.slice(0, 80),
      });
      continue;
    }

    const exactKey = `${row.instruction}|||${row.input}|||${row.output}`;
    if (options.deduplicateExact && exactSeen.has(exactKey)) {
      removedDuplicates += 1;
      flaggedRows.push({
        lineNumber,
        reason: 'Exact duplicate removed',
        preview: row.instruction.slice(0, 80),
      });
      continue;
    }
    exactSeen.add(exactKey);

    const normKey = `${normalizeFingerprint(row.instruction)}|||${normalizeFingerprint(row.output)}`;
    if (options.deduplicateNormalized && normSeen.has(normKey)) {
      removedDuplicates += 1;
      flaggedRows.push({
        lineNumber,
        reason: 'Normalized near-duplicate removed',
        preview: row.instruction.slice(0, 80),
      });
      continue;
    }
    normSeen.add(normKey);

    cleanedRows.push({
      id: `row_${cleanedRows.length + 1}`,
      ...row,
    });
  }

  // Deterministic Fisher-Yates shuffle
  const shuffled = [...cleanedRows];
  const rand = mulberry32(options.seed || 42);
  for (let i = shuffled.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
  }

  const splitIndex =
    shuffled.length <= 1
      ? shuffled.length
      : Math.max(1, Math.min(shuffled.length - 1, Math.round(shuffled.length * options.trainRatio)));

  const trainRows = shuffled.slice(0, splitIndex);
  const valRows = shuffled.slice(splitIndex);

  const estimatedTrainTokens = trainRows.reduce(
    (sum, r) => sum + estimateTokens(toChatMLString(r, options.systemPrompt)),
    0
  );
  const estimatedValTokens = valRows.reduce(
    (sum, r) => sum + estimateTokens(toChatMLString(r, options.systemPrompt)),
    0
  );

  return {
    rawCount,
    cleanedRows,
    removedDuplicates,
    flaggedRows,
    trainRows,
    valRows,
    estimatedTrainTokens,
    estimatedValTokens,
    schemaBreakdown,
    isSampleFixture,
  };
}
