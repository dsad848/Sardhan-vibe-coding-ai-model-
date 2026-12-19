import { useRef, useState } from 'react';
import { Upload, Check, Lock, Download, Copy, AlertTriangle } from 'lucide-react';
import { DEFAULT_EVAL_TASKS_JSONL } from '../data/defaults';
import { isProtectedArtifactConflict } from '../lib/diagnosticSchema';
import { parseEvalReportFile, triggerTextDownload } from '../lib/importers';
import {
  BENCHMARK_VERSION,
  FactoryState,
  ImportedEvalReport,
  PROTECTED_ADAPTER_ID,
  PublishApproval,
} from '../types/factory';

interface EvaluateViewProps {
  state: FactoryState;
  onImportEval: (
    role: 'base' | 'existing_adapter' | 'candidate_adapter',
    report: ImportedEvalReport | null
  ) => void;
  onUpdatePublish: (patch: Partial<PublishApproval>) => void;
}

export function EvaluateView({
  state,
  onImportEval,
  onUpdatePublish,
}: EvaluateViewProps) {
  const baseRef = useRef<HTMLInputElement>(null);
  const existingRef = useRef<HTMLInputElement>(null);
  const candidateRef = useRef<HTMLInputElement>(null);
  const [errorMsg, setErrorMsg] = useState('');
  const [copiedCmd, setCopiedCmd] = useState(false);

  const handleUpload = async (
    role: 'base' | 'existing_adapter' | 'candidate_adapter',
    e: React.ChangeEvent<HTMLInputElement>
  ) => {
    setErrorMsg('');
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const text = await file.text();
      const report = parseEvalReportFile(file.name, text, role);
      onImportEval(role, report);
    } catch (err) {
      setErrorMsg((err as Error).message);
    }
    e.target.value = '';
  };

  const base = state.importedEvalReports.base;
  const existing = state.importedEvalReports.existing_adapter;
  const candidate = state.importedEvalReports.candidate_adapter;
  const delta =
    base && candidate ? Number((candidate.passAt1 - base.passAt1).toFixed(1)) : null;

  // Detect reproducibility mismatches across imported reports
  const loadedReports = [base, existing, candidate].filter(Boolean) as ImportedEvalReport[];
  const mismatchWarnings: string[] = [];
  if (loadedReports.length >= 2) {
    const benchVersions = new Set(loadedReports.map((r) => r.benchmarkVersion));
    const dsVersions = new Set(loadedReports.map((r) => r.datasetVersion));
    const timeouts = new Set(loadedReports.map((r) => r.timeoutS ?? 'unspecified'));
    if (benchVersions.size > 1) {
      mismatchWarnings.push(
        `Reports use different benchmark versions (${Array.from(benchVersions).join(', ')}). Re-run with identical benchmark version for a fair comparison.`
      );
    }
    if (dsVersions.size > 1) {
      mismatchWarnings.push(
        `Reports use different dataset versions (${Array.from(dsVersions).join(', ')}).`
      );
    }
    if (timeouts.size > 1) {
      mismatchWarnings.push(
        `Reports use different execution timeouts (${Array.from(timeouts).join(', ')}s).`
      );
    }
  }

  const p = state.publishApproval;
  const repoConflict = isProtectedArtifactConflict(p.targetRepoId, [
    PROTECTED_ADAPTER_ID,
    state.protectedAdapter.name,
    state.protectedAdapter.pathOrRepo,
  ]);

  const approvalReady =
    p.diagnosticCompleted &&
    p.realEvalVerified &&
    p.existingAdapterUntouched &&
    p.licenseAttributionChecked &&
    p.explicitOverwriteConfirmed &&
    p.targetRepoId.trim().length > 0 &&
    !repoConflict;

  const publishCmd = `python3 scripts/export_and_publish.py${
    p.exportFormat !== 'adapter_only' ? ' --merge' : ''
  }${p.privateRepoDefault ? ' --private' : ''} --repo-id "${
    p.targetRepoId || 'your-hf-username/sardhan-coder-0.5b-lora-v1'
  }" --confirm-overwrite-non-protected --confirm-publish`;

  const copyPublishCmd = async () => {
    await navigator.clipboard.writeText(publishCmd);
    setCopiedCmd(true);
    setTimeout(() => setCopiedCmd(false), 1800);
  };

  const slots: Array<{
    role: 'base' | 'existing_adapter' | 'candidate_adapter';
    title: string;
    subtitle: string;
    report: ImportedEvalReport | null;
    ref: React.RefObject<HTMLInputElement | null>;
  }> = [
    {
      role: 'base',
      title: 'Base model',
      subtitle: state.baseModelId,
      report: base,
      ref: baseRef,
    },
    {
      role: 'existing_adapter',
      title: 'Existing adapter (protected)',
      subtitle: state.protectedAdapter.name,
      report: existing,
      ref: existingRef,
    },
    {
      role: 'candidate_adapter',
      title: 'New candidate adapter',
      subtitle: state.loraConfig.candidateAdapterName,
      report: candidate,
      ref: candidateRef,
    },
  ];

  const allTaskIds = Array.from(
    new Set([
      ...(base?.tasks.map((t) => t.taskId) ?? []),
      ...(existing?.tasks.map((t) => t.taskId) ?? []),
      ...(candidate?.tasks.map((t) => t.taskId) ?? []),
    ])
  );

  const harnessLabel = (r: ImportedEvalReport) => {
    if (r.harnessStatus === 'SANDBOX_UNAVAILABLE') {
      return { text: 'SANDBOX UNAVAILABLE', cls: 'text-warn' };
    }
    if (r.harnessStatus === 'BROKEN_HARNESS') {
      return { text: 'BROKEN HARNESS', cls: 'text-danger' };
    }
    if (r.harnessStatus === 'HEALTHY') {
      return { text: 'HEALTHY', cls: 'text-ok' };
    }
    return { text: 'UNKNOWN', cls: 'text-ink-muted' };
  };

  return (
    <div className="space-y-8">
      <header className="flex flex-col gap-4 md:flex-row md:items-end md:justify-between border-b border-border-hairline pb-6">
        <div className="space-y-2 max-w-2xl">
          <p className="text-xs font-medium text-ink-muted">
            Stage 06 · Benchmark {BENCHMARK_VERSION} · Reproducible Pass@1 comparison
          </p>
          <h1 className="text-2xl sm:text-3xl font-semibold tracking-tight text-ink">
            Evaluation, Comparison & Hub Export
          </h1>
          <p className="text-sm leading-relaxed text-ink-secondary">
            Import real JSON benchmark reports generated by{' '}
            <code className="font-mono text-xs bg-surface-subtle px-1 py-0.5 rounded">
              scripts/evaluate_model.py
            </code>
            . Genuine 0% scores are preserved faithfully and distinguished from harness failures or
            missing Docker sandboxes.
          </p>
        </div>

        <button
          type="button"
          onClick={() =>
            triggerTextDownload(
              'tasks.jsonl',
              DEFAULT_EVAL_TASKS_JSONL.map((t) => JSON.stringify(t)).join('\n') + '\n',
              'application/x-ndjson'
            )
          }
          className="min-h-[44px] inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-surface border border-border-hairline text-sm font-medium text-ink hover:bg-surface-subtle whitespace-nowrap shrink-0 cursor-pointer"
        >
          <Download className="w-4 h-4" />
          Download eval/tasks.jsonl
        </button>
      </header>

      {errorMsg && (
        <div className="rounded-xl bg-danger-soft border border-red-200 p-4 text-sm text-danger">
          {errorMsg}
        </div>
      )}

      {mismatchWarnings.length > 0 && (
        <div className="rounded-xl bg-warn-soft border border-amber-200 p-4 space-y-1.5 text-xs text-ink-secondary">
          <div className="flex items-center gap-1.5 font-semibold text-warn">
            <AlertTriangle className="w-4 h-4 shrink-0" />
            Comparison fairness warning
          </div>
          <ul className="list-disc list-inside space-y-0.5">
            {mismatchWarnings.map((w, idx) => (
              <li key={idx}>{w}</li>
            ))}
          </ul>
        </div>
      )}

      {/* Three-Way Upload & Comparison Cards */}
      <section className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {slots.map((slot) => {
          const r = slot.report;
          const h = r ? harnessLabel(r) : null;
          return (
            <div
              key={slot.role}
              className="bg-surface border border-border-hairline rounded-xl p-5 flex flex-col justify-between gap-4"
            >
              <div className="space-y-2">
                <div className="text-xs text-ink-muted truncate">{slot.subtitle}</div>
                <h2 className="text-base font-semibold text-ink">{slot.title}</h2>
                {r ? (
                  <div className="pt-1 space-y-2">
                    <div className="text-3xl font-semibold text-ink tabular-nums">
                      {r.passAt1}%
                    </div>
                    <div className="text-xs text-ink-secondary tabular-nums">
                      {r.passedTasks} passed · {r.failedTasks} failed ({r.totalTasks} total)
                    </div>
                    <div className="text-[11px] space-y-1 pt-1 border-t border-border-hairline">
                      <div className="flex justify-between">
                        <span className="text-ink-muted">Harness status</span>
                        <span className={`font-medium ${h?.cls}`}>{h?.text}</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-ink-muted">Sandbox mode</span>
                        <span className="font-mono text-ink">{r.sandboxMode ?? 'unspecified'}</span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-ink-muted">Benchmark / dataset</span>
                        <span className="font-mono text-ink truncate max-w-[140px]">
                          {r.benchmarkVersion}
                        </span>
                      </div>
                      {typeof r.avgGenerationTimeS === 'number' && (
                        <div className="flex justify-between">
                          <span className="text-ink-muted">Avg generation time</span>
                          <span className="font-mono tabular-nums text-ink">
                            {r.avgGenerationTimeS}s
                          </span>
                        </div>
                      )}
                    </div>

                    {Object.keys(r.errorCounts).length > 0 && (
                      <div className="pt-1 border-t border-border-hairline space-y-0.5 text-[11px]">
                        {Object.entries(r.errorCounts).map(([errType, count]) => (
                          <div key={errType} className="flex justify-between">
                            <span className="font-mono text-ink-muted">{errType}</span>
                            <span className="font-mono tabular-nums text-danger">{count}</span>
                          </div>
                        ))}
                      </div>
                    )}

                    <div className="text-[11px] text-ink-muted truncate">{r.fileName}</div>
                  </div>
                ) : (
                  <div className="pt-2 text-xs text-ink-muted">
                    No report uploaded yet. Run evaluate_model.py and import its JSON output.
                  </div>
                )}
              </div>

              <div className="flex items-center gap-2">
                <input
                  ref={slot.ref}
                  type="file"
                  accept=".json"
                  onChange={(e) => handleUpload(slot.role, e)}
                  className="hidden"
                />
                <button
                  type="button"
                  onClick={() => slot.ref.current?.click()}
                  className="min-h-[40px] flex-1 inline-flex items-center justify-center gap-1.5 px-3 py-2 rounded-lg border border-border-hairline text-xs font-medium text-ink hover:bg-surface-subtle cursor-pointer whitespace-nowrap"
                >
                  <Upload className="w-3.5 h-3.5" />
                  {r ? 'Replace JSON' : 'Import JSON'}
                </button>
                {r && (
                  <button
                    type="button"
                    onClick={() => onImportEval(slot.role, null)}
                    className="min-h-[40px] px-3 py-2 rounded-lg border border-border-hairline text-xs text-ink-muted hover:text-danger cursor-pointer"
                  >
                    Clear
                  </button>
                )}
              </div>
            </div>
          );
        })}
      </section>

      {delta !== null && (
        <section className="bg-surface border border-border-hairline rounded-xl p-5 flex items-center justify-between gap-4">
          <div className="text-sm text-ink-secondary">
            Measured Pass@1 delta (candidate vs base model)
          </div>
          <div
            className={`text-xl font-semibold tabular-nums ${
              delta > 0 ? 'text-ok' : delta < 0 ? 'text-danger' : 'text-ink'
            }`}
          >
            {delta > 0 ? `+${delta}%` : `${delta}%`}
          </div>
        </section>
      )}

      {/* Per-task comparison table */}
      {allTaskIds.length > 0 && (
        <section className="bg-surface border border-border-hairline rounded-xl overflow-hidden">
          <div className="px-5 py-3.5 border-b border-border-hairline text-sm font-semibold text-ink">
            Per-task unit test comparison
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-canvas text-ink-muted border-b border-border-hairline">
                <tr>
                  <th className="py-2.5 px-4 font-medium">Task ID</th>
                  <th className="py-2.5 px-4 font-medium">Base model</th>
                  <th className="py-2.5 px-4 font-medium">Existing adapter</th>
                  <th className="py-2.5 px-4 font-medium">Candidate adapter</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border-hairline">
                {allTaskIds.map((id) => {
                  const renderCell = (r: ImportedEvalReport | null) => {
                    const t = r?.tasks.find((item) => item.taskId === id);
                    if (!t) return <span className="text-ink-muted">—</span>;
                    return t.passed ? (
                      <span className="text-ok font-medium">PASS</span>
                    ) : (
                      <span className="text-danger font-medium">
                        FAIL ({t.errorType ?? 'error'})
                      </span>
                    );
                  };
                  return (
                    <tr key={id} className="hover:bg-canvas/50">
                      <td className="py-2.5 px-4 font-mono text-ink">{id}</td>
                      <td className="py-2.5 px-4">{renderCell(base)}</td>
                      <td className="py-2.5 px-4">{renderCell(existing)}</td>
                      <td className="py-2.5 px-4">{renderCell(candidate)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* Starter Benchmark Suite Viewer */}
      <section className="space-y-3">
        <div className="space-y-1">
          <h2 className="text-lg font-semibold text-ink">
            Starter Python unit-test suite (eval/tasks.jsonl)
          </h2>
          <p className="text-xs text-ink-secondary">
            Every task includes a canonical solution so{' '}
            <code className="font-mono">scripts/diagnose_benchmark.py</code> can verify the harness
            scores 100% before benchmarking any model.
          </p>
        </div>

        <div className="bg-surface border border-border-hairline rounded-xl divide-y divide-border-hairline">
          {DEFAULT_EVAL_TASKS_JSONL.map((task) => (
            <div
              key={task.task_id}
              className="p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-2 text-xs"
            >
              <div className="space-y-0.5 max-w-2xl">
                <div className="font-mono font-medium text-ink">{task.task_id}</div>
                <div className="text-ink-secondary">{task.prompt}</div>
              </div>
              <div className="font-mono text-ink-muted shrink-0">
                entry: {task.entry_point}
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* Approval-Gated Export & Hub Publishing */}
      <section className="bg-surface border border-border-hairline rounded-xl p-5 sm:p-6 space-y-5">
        <div className="space-y-1">
          <div className="flex items-center gap-1.5 text-xs font-medium text-ink-muted">
            <Lock className="w-3.5 h-3.5" />
            Manual approval required — dry-run by default, never auto-publishes
          </div>
          <h2 className="text-lg font-semibold text-ink">
            Export adapter & Hugging Face Hub publishing
          </h2>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          <div>
            <label htmlFor="hf-repo" className="block text-xs font-medium text-ink mb-1">
              Target Hugging Face repo ID (new repo)
            </label>
            <input
              id="hf-repo"
              type="text"
              value={p.targetRepoId}
              onChange={(e) => onUpdatePublish({ targetRepoId: e.target.value })}
              placeholder="your-username/sardhan-coder-0.5b-lora-v1"
              className="w-full min-h-[44px] rounded-lg border border-border-hairline px-3 text-sm font-mono text-ink"
            />
            {repoConflict && (
              <div className="mt-1 text-xs text-danger">
                Blocked: target repo overlaps protected adapter {PROTECTED_ADAPTER_ID}.
              </div>
            )}
          </div>
          <div>
            <label htmlFor="export-fmt" className="block text-xs font-medium text-ink mb-1">
              Export artifact format
            </label>
            <select
              id="export-fmt"
              value={p.exportFormat}
              onChange={(e) =>
                onUpdatePublish({
                  exportFormat: e.target.value as PublishApproval['exportFormat'],
                })
              }
              className="w-full min-h-[44px] rounded-lg border border-border-hairline bg-surface px-3 text-sm"
            >
              <option value="adapter_only">LoRA adapter + tokenizer only (compact)</option>
              <option value="merged_fp16">Merged FP16 standalone model</option>
              <option value="both">Both adapter and merged model</option>
            </select>
          </div>
        </div>

        <div className="space-y-2 text-sm">
          {(
            [
              ['diagnosticCompleted', 'Verified schema v1.0.0 diagnostic report passed (6/6)'],
              ['realEvalVerified', 'Real benchmark Pass@1 report reviewed (no invented scores)'],
              ['existingAdapterUntouched', `Confirmed target repo does NOT overwrite ${PROTECTED_ADAPTER_ID}`],
              ['licenseAttributionChecked', 'Apache-2.0 attribution for Qwen2.5-Coder-0.5B-Instruct included'],
              ['privateRepoDefault', 'Create Hugging Face repository as private initially'],
              ['explicitOverwriteConfirmed', 'Explicitly confirm export writes only to non-protected output directories'],
            ] as const
          ).map(([field, label]) => (
            <label
              key={field}
              className="flex items-center gap-3 min-h-[34px] cursor-pointer text-ink-secondary"
            >
              <input
                type="checkbox"
                checked={Boolean(p[field])}
                onChange={(e) => onUpdatePublish({ [field]: e.target.checked })}
                className="w-4 h-4 accent-accent rounded"
              />
              <span>{label}</span>
            </label>
          ))}
        </div>

        <div className="space-y-2 pt-3 border-t border-border-hairline">
          <div className="flex items-center justify-between gap-2">
            <span className="text-xs font-medium text-ink">
              {approvalReady
                ? 'Approval checklist complete — review CLI command before running'
                : 'Complete checklist and non-conflicting repo ID to unlock publish command'}
            </span>
            {approvalReady && (
              <button
                type="button"
                onClick={copyPublishCmd}
                className="min-h-[36px] inline-flex items-center gap-1.5 px-3 py-1 rounded-lg border border-border-hairline text-xs font-medium text-ink hover:bg-surface-subtle cursor-pointer"
              >
                {copiedCmd ? (
                  <Check className="w-3.5 h-3.5 text-ok" />
                ) : (
                  <Copy className="w-3.5 h-3.5" />
                )}
                {copiedCmd ? 'Copied' : 'Copy'}
              </button>
            )}
          </div>
          <pre className="rounded-lg bg-code-bg text-code-ink font-mono text-xs p-3.5 overflow-x-auto">
            {approvalReady
              ? publishCmd
              : '# Publish command locked — dry-run only:\npython3 scripts/export_and_publish.py'}
          </pre>
        </div>
      </section>
    </div>
  );
}
