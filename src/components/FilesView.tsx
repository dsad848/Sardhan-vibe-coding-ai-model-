import { useMemo, useState } from 'react';
import { Copy, Check, Download, FileCode } from 'lucide-react';
import { generateRepoFiles, triggerTextDownload } from '../lib/projectGenerator';
import { FactoryState, PreparedDatasetResult } from '../types/factory';

interface FilesViewProps {
  state: FactoryState;
  preparedDataset: PreparedDatasetResult | null;
  onExportZip: () => void;
  exporting: boolean;
}

export function FilesView({
  state,
  preparedDataset,
  onExportZip,
  exporting,
}: FilesViewProps) {
  const files = useMemo(
    () => generateRepoFiles(state, preparedDataset),
    [state, preparedDataset]
  );
  const [selectedPath, setSelectedPath] = useState(files[0]?.path ?? 'README.md');
  const [copied, setCopied] = useState(false);

  const activeFile = files.find((f) => f.path === selectedPath) ?? files[0];

  const handleCopy = async () => {
    await navigator.clipboard.writeText(activeFile.content);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  return (
    <div className="space-y-8">
      <header className="flex flex-col gap-4 md:flex-row md:items-end md:justify-between border-b border-border-hairline pb-6">
        <div className="space-y-2 max-w-2xl">
          <p className="text-xs font-medium text-ink-muted">
            {files.length} generated files · GitHub-ready · Android & Termux docs included
          </p>
          <h1 className="text-2xl sm:text-3xl font-semibold tracking-tight text-ink">
            Project Files & Documentation
          </h1>
          <p className="text-sm leading-relaxed text-ink-secondary">
            Every script, YAML config, Gradio app, unit test, GitHub Actions workflow, and Android
            setup guide below updates live from your workbench settings.
          </p>
        </div>

        <button
          type="button"
          onClick={onExportZip}
          disabled={exporting}
          className="min-h-[44px] inline-flex items-center gap-2 px-5 py-2.5 rounded-lg bg-accent text-white text-sm font-medium hover:bg-accent-hover transition-colors whitespace-nowrap shrink-0 cursor-pointer disabled:opacity-60"
        >
          <Download className="w-4 h-4" />
          {exporting ? 'Packing ZIP...' : 'Download Complete Repo (.zip)'}
        </button>
      </header>

      <section className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
        <div className="lg:col-span-4 bg-surface border border-border-hairline rounded-xl divide-y divide-border-hairline max-h-[640px] overflow-y-auto">
          {files.map((file) => {
            const active = file.path === activeFile.path;
            return (
              <button
                key={file.path}
                type="button"
                onClick={() => setSelectedPath(file.path)}
                className={`w-full text-left px-4 py-3 flex items-start gap-2.5 cursor-pointer transition-colors ${
                  active ? 'bg-accent-soft text-accent' : 'hover:bg-canvas/70 text-ink'
                }`}
              >
                <FileCode className="w-4 h-4 shrink-0 mt-0.5 opacity-70" />
                <div className="min-w-0">
                  <div className="font-mono text-xs font-medium truncate">{file.path}</div>
                  <div className="text-[11px] text-ink-muted line-clamp-1 mt-0.5">
                    {file.description}
                  </div>
                </div>
              </button>
            );
          })}
        </div>

        <div className="lg:col-span-8 bg-surface border border-border-hairline rounded-xl overflow-hidden">
          <div className="px-4 py-3 border-b border-border-hairline flex flex-wrap items-center justify-between gap-3">
            <div className="min-w-0">
              <div className="font-mono text-xs font-semibold text-ink truncate">
                {activeFile.path}
              </div>
              <div className="text-[11px] text-ink-muted">{activeFile.description}</div>
            </div>

            <div className="flex items-center gap-2 shrink-0">
              <button
                type="button"
                onClick={handleCopy}
                className="min-h-[38px] inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-border-hairline text-xs font-medium text-ink hover:bg-surface-subtle cursor-pointer"
              >
                {copied ? <Check className="w-3.5 h-3.5 text-ok" /> : <Copy className="w-3.5 h-3.5" />}
                {copied ? 'Copied' : 'Copy'}
              </button>
              <button
                type="button"
                onClick={() =>
                  triggerTextDownload(
                    activeFile.path.split('/').pop() ?? 'file.txt',
                    activeFile.content
                  )
                }
                className="min-h-[38px] inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-border-hairline text-xs font-medium text-ink hover:bg-surface-subtle cursor-pointer"
              >
                <Download className="w-3.5 h-3.5" />
                Download
              </button>
            </div>
          </div>

          <pre className="bg-code-bg text-code-ink font-mono text-xs leading-relaxed p-4 overflow-auto max-h-[580px]">
            {activeFile.content}
          </pre>
        </div>
      </section>
    </div>
  );
}
