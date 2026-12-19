import { useRef, useState } from 'react';
import { Upload, Download, Trash2, AlertCircle } from 'lucide-react';
import { SAMPLE_FIXTURE_JSONL } from '../data/defaults';
import { rowToChatMLObject } from '../lib/datasetEngine';
import { triggerTextDownload } from '../lib/importers';
import { DatasetPipelineOptions, PreparedDatasetResult } from '../types/factory';

interface DatasetViewProps {
  rawDatasetText: string;
  datasetSourceName: string;
  isSampleFixture: boolean;
  options: DatasetPipelineOptions;
  result: PreparedDatasetResult | null;
  onChangeRaw: (text: string, sourceName: string, isSample: boolean) => void;
  onUpdateOptions: (patch: Partial<DatasetPipelineOptions>) => void;
  onClear: () => void;
}

export function DatasetView({
  rawDatasetText,
  datasetSourceName,
  isSampleFixture,
  options,
  result,
  onChangeRaw,
  onUpdateOptions,
  onClear,
}: DatasetViewProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [previewTab, setPreviewTab] = useState<'train' | 'val' | 'flagged'>('train');
  const [uploadError, setUploadError] = useState('');

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    setUploadError('');
    const file = e.target.files?.[0];
    if (!file) return;
    if (file.size > 20 * 1024 * 1024) {
      setUploadError(
        'File exceeds 20 MB browser limit. Use scripts/prepare_dataset.py for large datasets.'
      );
      return;
    }
    const text = await file.text();
    onChangeRaw(text, file.name, false);
    e.target.value = '';
  };

  const downloadSplit = (kind: 'train' | 'val') => {
    if (!result) return;
    const rows = kind === 'train' ? result.trainRows : result.valRows;
    const content =
      rows.map((r) => JSON.stringify(rowToChatMLObject(r, options.systemPrompt))).join('\n') + '\n';
    triggerTextDownload(`${kind}.jsonl`, content, 'application/x-ndjson');
  };

  const downloadReport = () => {
    if (!result) return;
    triggerTextDownload(
      'dataset_report.json',
      JSON.stringify(
        {
          source_name: datasetSourceName,
          is_sample_fixture: isSampleFixture,
          raw_count: result.rawCount,
          cleaned_count: result.cleanedRows.length,
          removed_duplicates: result.removedDuplicates,
          flagged_count: result.flaggedRows.length,
          train_count: result.trainRows.length,
          val_count: result.valRows.length,
          estimated_train_tokens: result.estimatedTrainTokens,
          estimated_val_tokens: result.estimatedValTokens,
          schema_breakdown: result.schemaBreakdown,
          train_ratio: options.trainRatio,
          seed: options.seed,
        },
        null,
        2
      ),
      'application/json'
    );
  };

  const activeRows =
    previewTab === 'train' ? result?.trainRows ?? [] : result?.valRows ?? [];

  return (
    <div className="space-y-8">
      <header className="flex flex-col gap-4 md:flex-row md:items-end md:justify-between border-b border-border-hairline pb-6">
        <div className="space-y-2 max-w-2xl">
          <p className="text-xs font-medium text-ink-muted">
            Stage 03 · Runs locally inside your browser (zero uploads)
          </p>
          <h1 className="text-2xl sm:text-3xl font-semibold tracking-tight text-ink">
            Dataset Lab
          </h1>
          <p className="text-sm leading-relaxed text-ink-secondary">
            Upload or paste JSONL, JSON, or CSV coding examples. Clean formatting, remove
            duplicates and stubs, convert to Qwen2.5 ChatML, and export a deterministic train/val
            split.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5 shrink-0">
          <input
            ref={fileInputRef}
            type="file"
            accept=".jsonl,.json,.csv,.txt"
            onChange={handleFileChange}
            className="hidden"
          />
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="min-h-[44px] inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-accent text-white text-sm font-medium hover:bg-accent-hover transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Upload className="w-4 h-4" />
            Upload dataset
          </button>
          <button
            type="button"
            onClick={() => onChangeRaw(SAMPLE_FIXTURE_JSONL, 'format_test_fixture.jsonl', true)}
            className="min-h-[44px] inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-surface border border-border-hairline text-sm font-medium text-ink hover:bg-surface-subtle transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            Load 8-row format fixture
          </button>
          {rawDatasetText && (
            <button
              type="button"
              onClick={onClear}
              aria-label="Clear loaded dataset"
              className="min-h-[44px] min-w-[44px] inline-flex items-center justify-center rounded-lg border border-border-hairline text-ink-secondary hover:text-danger hover:bg-danger-soft transition-colors cursor-pointer"
            >
              <Trash2 className="w-4 h-4" />
            </button>
          )}
        </div>
      </header>

      {uploadError && (
        <div className="rounded-xl bg-danger-soft border border-red-200 p-4 text-sm text-danger flex items-center gap-2">
          <AlertCircle className="w-4 h-4 shrink-0" />
          {uploadError}
        </div>
      )}

      {isSampleFixture && result && (
        <div className="rounded-xl bg-warn-soft border border-amber-200 p-4 text-sm text-ink">
          <span className="font-semibold text-warn">Format test fixture active:</span> these 8
          rows only demonstrate cleaning, deduplication, and ChatML conversion. They are NOT
          included as training data in the exported repository ZIP. Upload your real coding dataset
          before training.
        </div>
      )}

      {/* Metrics Strip */}
      <section className="grid grid-cols-2 lg:grid-cols-5 gap-4">
        <div className="bg-surface border border-border-hairline rounded-xl p-4">
          <div className="text-xs text-ink-muted">Raw rows</div>
          <div className="mt-1 text-2xl font-semibold text-ink tabular-nums">
            {result?.rawCount ?? 0}
          </div>
        </div>
        <div className="bg-surface border border-border-hairline rounded-xl p-4">
          <div className="text-xs text-ink-muted">Cleaned valid</div>
          <div className="mt-1 text-2xl font-semibold text-ok tabular-nums">
            {result?.cleanedRows.length ?? 0}
          </div>
        </div>
        <div className="bg-surface border border-border-hairline rounded-xl p-4">
          <div className="text-xs text-ink-muted">Duplicates removed</div>
          <div className="mt-1 text-2xl font-semibold text-ink tabular-nums">
            {result?.removedDuplicates ?? 0}
          </div>
        </div>
        <div className="bg-surface border border-border-hairline rounded-xl p-4">
          <div className="text-xs text-ink-muted">Train split</div>
          <div className="mt-1 text-2xl font-semibold text-ink tabular-nums">
            {result?.trainRows.length ?? 0}
          </div>
          <div className="text-xs text-ink-muted tabular-nums">
            ~{result?.estimatedTrainTokens.toLocaleString() ?? 0} tokens
          </div>
        </div>
        <div className="bg-surface border border-border-hairline rounded-xl p-4 col-span-2 lg:col-span-1">
          <div className="text-xs text-ink-muted">Validation split</div>
          <div className="mt-1 text-2xl font-semibold text-ink tabular-nums">
            {result?.valRows.length ?? 0}
          </div>
          <div className="text-xs text-ink-muted tabular-nums">
            ~{result?.estimatedValTokens.toLocaleString() ?? 0} tokens
          </div>
        </div>
      </section>

      {/* Input & Pipeline Controls */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <div className="lg:col-span-7 bg-surface border border-border-hairline rounded-xl p-5 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <label htmlFor="raw-dataset-input" className="text-sm font-semibold text-ink">
              Raw dataset input {datasetSourceName ? `· ${datasetSourceName}` : ''}
            </label>
            <span className="text-xs text-ink-muted">
              Supports messages[], instruction/output, prompt/completion, CSV
            </span>
          </div>
          <textarea
            id="raw-dataset-input"
            rows={10}
            value={rawDatasetText}
            onChange={(e) => onChangeRaw(e.target.value, 'pasted_input.jsonl', false)}
            placeholder='{"instruction": "Write a Python function...", "input": "", "output": "```python\ndef ...\n```"}'
            className="w-full rounded-lg border border-border-hairline bg-code-bg text-code-ink font-mono text-xs leading-relaxed p-3.5 resize-y"
          />
          <div>
            <label htmlFor="sys-prompt" className="block text-xs font-medium text-ink mb-1">
              ChatML system prompt (shared with training & evaluation)
            </label>
            <input
              id="sys-prompt"
              type="text"
              value={options.systemPrompt}
              onChange={(e) => onUpdateOptions({ systemPrompt: e.target.value })}
              className="w-full min-h-[44px] rounded-lg border border-border-hairline bg-canvas/50 px-3 text-xs text-ink"
            />
          </div>
        </div>

        <div className="lg:col-span-5 bg-surface border border-border-hairline rounded-xl p-5 space-y-4">
          <h2 className="text-sm font-semibold text-ink">Cleaning, validation & split rules</h2>

          <div className="space-y-2.5 text-sm">
            {[
              ['stripEmpty', 'Drop empty instructions or outputs'],
              ['normalizeLineEndings', 'Normalize CRLF line endings & strip BOM'],
              ['deduplicateExact', 'Remove exact duplicates'],
              ['deduplicateNormalized', 'Remove normalized near-duplicates'],
              ['removeStubOutputs', 'Drop TODO / pass / placeholder stubs'],
              ['requireCodeFenceOrDef', 'Require Python code block or def/class'],
            ].map(([key, label]) => (
              <label key={key} className="flex items-center gap-3 min-h-[36px] cursor-pointer">
                <input
                  type="checkbox"
                  checked={Boolean(options[key as keyof DatasetPipelineOptions])}
                  onChange={(e) => onUpdateOptions({ [key]: e.target.checked })}
                  className="w-4 h-4 accent-accent rounded"
                />
                <span className="text-ink-secondary">{label}</span>
              </label>
            ))}
          </div>

          <div className="grid grid-cols-2 gap-3 pt-2 border-t border-border-hairline">
            <div>
              <label htmlFor="min-out" className="block text-xs text-ink-muted mb-1">
                Min output chars
              </label>
              <input
                id="min-out"
                type="number"
                min={1}
                value={options.minOutputChars}
                onChange={(e) =>
                  onUpdateOptions({ minOutputChars: Math.max(1, Number(e.target.value) || 1) })
                }
                className="w-full min-h-[42px] rounded-lg border border-border-hairline px-3 text-sm tabular-nums"
              />
            </div>
            <div>
              <label htmlFor="max-chars" className="block text-xs text-ink-muted mb-1">
                Max total chars
              </label>
              <input
                id="max-chars"
                type="number"
                min={256}
                step={256}
                value={options.maxTotalChars}
                onChange={(e) =>
                  onUpdateOptions({ maxTotalChars: Math.max(256, Number(e.target.value) || 12000) })
                }
                className="w-full min-h-[42px] rounded-lg border border-border-hairline px-3 text-sm tabular-nums"
              />
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label htmlFor="split-ratio" className="block text-xs text-ink-muted mb-1 tabular-nums">
                Train ratio ({Math.round(options.trainRatio * 100)}% /{' '}
                {100 - Math.round(options.trainRatio * 100)}%)
              </label>
              <input
                id="split-ratio"
                type="range"
                min={0.7}
                max={0.95}
                step={0.05}
                value={options.trainRatio}
                onChange={(e) => onUpdateOptions({ trainRatio: Number(e.target.value) })}
                className="w-full accent-accent min-h-[36px]"
              />
            </div>
            <div>
              <label htmlFor="split-seed" className="block text-xs text-ink-muted mb-1">
                Split seed
              </label>
              <input
                id="split-seed"
                type="number"
                value={options.seed}
                onChange={(e) => onUpdateOptions({ seed: Number(e.target.value) || 42 })}
                className="w-full min-h-[42px] rounded-lg border border-border-hairline px-3 text-sm tabular-nums"
              />
            </div>
          </div>

          {result && result.cleanedRows.length > 0 && (
            <div className="flex flex-wrap gap-2 pt-2 border-t border-border-hairline">
              <button
                type="button"
                onClick={() => downloadSplit('train')}
                className="min-h-[42px] inline-flex items-center gap-1.5 px-3 py-2 rounded-lg bg-surface border border-border-hairline text-xs font-medium text-ink hover:bg-surface-subtle cursor-pointer whitespace-nowrap"
              >
                <Download className="w-3.5 h-3.5" />
                train.jsonl
              </button>
              <button
                type="button"
                onClick={() => downloadSplit('val')}
                className="min-h-[42px] inline-flex items-center gap-1.5 px-3 py-2 rounded-lg bg-surface border border-border-hairline text-xs font-medium text-ink hover:bg-surface-subtle cursor-pointer whitespace-nowrap"
              >
                <Download className="w-3.5 h-3.5" />
                val.jsonl
              </button>
              <button
                type="button"
                onClick={downloadReport}
                className="min-h-[42px] inline-flex items-center gap-1.5 px-3 py-2 rounded-lg bg-surface border border-border-hairline text-xs font-medium text-ink hover:bg-surface-subtle cursor-pointer whitespace-nowrap"
              >
                <Download className="w-3.5 h-3.5" />
                report.json
              </button>
            </div>
          )}
        </div>
      </section>

      {/* Preview Table */}
      <section className="bg-surface border border-border-hairline rounded-xl overflow-hidden">
        <div className="px-5 py-3.5 border-b border-border-hairline flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-1 p-1 bg-canvas rounded-lg border border-border-hairline">
            {(
              [
                ['train', `Train (${result?.trainRows.length ?? 0})`],
                ['val', `Val (${result?.valRows.length ?? 0})`],
                ['flagged', `Flagged / removed (${result?.flaggedRows.length ?? 0})`],
              ] as const
            ).map(([id, label]) => (
              <button
                key={id}
                type="button"
                onClick={() => setPreviewTab(id)}
                className={`min-h-[36px] px-3 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  previewTab === id
                    ? 'bg-surface text-ink shadow-sm border border-border-hairline'
                    : 'text-ink-secondary hover:text-ink'
                }`}
              >
                {label}
              </button>
            ))}
          </div>
          <span className="text-xs text-ink-muted">Showing up to 25 rows</span>
        </div>

        {!result || result.rawCount === 0 ? (
          <div className="p-10 text-center space-y-2">
            <div className="text-sm font-medium text-ink">No dataset loaded yet</div>
            <p className="text-xs text-ink-muted max-w-md mx-auto">
              Upload a real JSONL, JSON, or CSV file, paste rows above, or load the 8-row format
              fixture to test deduplication, fence validation, and splitting.
            </p>
          </div>
        ) : previewTab === 'flagged' ? (
          result.flaggedRows.length === 0 ? (
            <div className="p-8 text-center text-sm text-ok">
              Zero rows flagged or removed under current rules.
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-canvas text-ink-muted border-b border-border-hairline">
                  <tr>
                    <th className="py-2.5 px-4 font-medium">Line</th>
                    <th className="py-2.5 px-4 font-medium">Reason</th>
                    <th className="py-2.5 px-4 font-medium">Preview</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-border-hairline">
                  {result.flaggedRows.slice(0, 25).map((item, idx) => (
                    <tr key={idx} className="hover:bg-canvas/50">
                      <td className="py-2.5 px-4 font-mono tabular-nums text-ink-muted">
                        {item.lineNumber}
                      </td>
                      <td className="py-2.5 px-4 text-danger font-medium">{item.reason}</td>
                      <td className="py-2.5 px-4 font-mono text-ink-secondary max-w-md truncate">
                        {item.preview}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )
        ) : activeRows.length === 0 ? (
          <div className="p-8 text-center text-sm text-ink-muted">No rows in this split.</div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-canvas text-ink-muted border-b border-border-hairline">
                <tr>
                  <th className="py-2.5 px-4 font-medium">ID</th>
                  <th className="py-2.5 px-4 font-medium">Schema</th>
                  <th className="py-2.5 px-4 font-medium">Instruction</th>
                  <th className="py-2.5 px-4 font-medium">Output preview</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border-hairline">
                {activeRows.slice(0, 25).map((row) => (
                  <tr key={row.id} className="hover:bg-canvas/50">
                    <td className="py-2.5 px-4 font-mono text-ink-muted whitespace-nowrap">
                      {row.id}
                    </td>
                    <td className="py-2.5 px-4 text-ink-secondary whitespace-nowrap">
                      {row.sourceSchema}
                    </td>
                    <td className="py-2.5 px-4 text-ink max-w-xs truncate">{row.instruction}</td>
                    <td className="py-2.5 px-4 font-mono text-ink-secondary max-w-sm truncate">
                      {row.output.replace(/\n/g, ' ')}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
