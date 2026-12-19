import { useMemo, useRef, useState } from 'react';
import {
  CheckCircle2,
  AlertTriangle,
  Clock,
  Download,
  Upload,
  Copy,
  Check,
  XCircle,
  Lock,
  Trash2,
} from 'lucide-react';
import {
  buildQwenChatMLPrompt,
  extractGeneratedPython,
  inspectPythonStructure,
} from '../lib/diagnosticEngine';
import {
  buildUnifiedDiagnosticReport,
  evaluateStrictDiagnosticGate,
} from '../lib/diagnosticSchema';
import { parseDiagnosticReportFile, triggerTextDownload } from '../lib/importers';
import {
  BENCHMARK_VERSION,
  CheckStatus,
  DIAGNOSTIC_SCHEMA_VERSION,
  DiagnosticCheckItem,
  FactoryState,
  UnifiedDiagnosticReport,
} from '../types/factory';

interface DiagnosticViewProps {
  state: FactoryState;
  datasetFingerprint?: string;
  onUpdateCheck: (id: DiagnosticCheckItem['id'], patch: Partial<DiagnosticCheckItem>) => void;
  onImportDiagnosticReport: (report: UnifiedDiagnosticReport | null) => void;
  onUpdateSamplePrompt: (val: string) => void;
  onUpdateSampleOutput: (val: string) => void;
  onOpenTrain: () => void;
}

export function DiagnosticView({
  state,
  datasetFingerprint,
  onUpdateCheck,
  onImportDiagnosticReport,
  onUpdateSamplePrompt,
  onUpdateSampleOutput,
  onOpenTrain,
}: DiagnosticViewProps) {
  const fileRef = useRef<HTMLInputElement>(null);
  const [copiedPrompt, setCopiedPrompt] = useState(false);
  const [importError, setImportError] = useState('');

  const extraction = useMemo(
    () => extractGeneratedPython(state.diagnosticSampleOutput),
    [state.diagnosticSampleOutput]
  );

  const naiveSyntax = useMemo(
    () => inspectPythonStructure(extraction.naiveCode),
    [extraction.naiveCode]
  );

  const robustSyntax = useMemo(
    () => inspectPythonStructure(extraction.robustCode),
    [extraction.robustCode]
  );

  const chatmlPrompt = useMemo(
    () => buildQwenChatMLPrompt(state.datasetOptions.systemPrompt, state.diagnosticSamplePrompt),
    [state.datasetOptions.systemPrompt, state.diagnosticSamplePrompt]
  );

  const gate = useMemo(
    () =>
      evaluateStrictDiagnosticGate(
        state,
        datasetFingerprint,
        state.loraConfig.datasetVersion
      ),
    [state, datasetFingerprint]
  );

  const handleDownloadReport = () => {
    const payload = buildUnifiedDiagnosticReport(
      state,
      datasetFingerprint,
      state.loraConfig.datasetVersion
    );
    triggerTextDownload(
      'diagnostic_report.json',
      JSON.stringify(payload, null, 2) + '\n',
      'application/json'
    );
  };

  const handleImportReport = async (e: React.ChangeEvent<HTMLInputElement>) => {
    setImportError('');
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const text = await file.text();
      const report = parseDiagnosticReportFile(text, {
        baseModelId: state.baseModelId,
        protectedAdapterId: state.protectedAdapter.name,
        benchmarkVersion: BENCHMARK_VERSION,
      });
      onImportDiagnosticReport(report);
    } catch (err) {
      setImportError((err as Error).message);
    }
    e.target.value = '';
  };

  const handleCopyPrompt = async () => {
    await navigator.clipboard.writeText(chatmlPrompt);
    setCopiedPrompt(true);
    setTimeout(() => setCopiedPrompt(false), 1800);
  };

  const statusButtonClass = (current: CheckStatus, target: CheckStatus) => {
    const active = current === target;
    if (!active) {
      return 'min-h-[40px] px-2.5 py-1.5 text-xs font-medium rounded-md text-ink-secondary hover:text-ink hover:bg-surface-subtle transition-colors whitespace-nowrap shrink-0 cursor-pointer';
    }
    if (target === 'pass') {
      return 'min-h-[40px] px-2.5 py-1.5 text-xs font-medium rounded-md bg-ok-soft text-ok border border-emerald-200 whitespace-nowrap shrink-0 cursor-pointer';
    }
    if (target === 'issue') {
      return 'min-h-[40px] px-2.5 py-1.5 text-xs font-medium rounded-md bg-warn-soft text-warn border border-amber-200 whitespace-nowrap shrink-0 cursor-pointer';
    }
    if (target === 'fail') {
      return 'min-h-[40px] px-2.5 py-1.5 text-xs font-medium rounded-md bg-danger-soft text-danger border border-red-200 whitespace-nowrap shrink-0 cursor-pointer';
    }
    return 'min-h-[40px] px-2.5 py-1.5 text-xs font-medium rounded-md bg-surface text-ink border border-border-hairline shadow-sm whitespace-nowrap shrink-0 cursor-pointer';
  };

  const unresolvedCount = gate.issueCount + gate.failCount + gate.pendingCount;

  return (
    <div className="space-y-8">
      <header className="flex flex-col gap-4 md:flex-row md:items-end md:justify-between border-b border-border-hairline pb-6">
        <div className="space-y-2 max-w-2xl">
          <p className="text-xs font-medium text-ink-muted">
            Stage 01 · Strict schema v{DIAGNOSTIC_SCHEMA_VERSION} · Benchmark {BENCHMARK_VERSION}
          </p>
          <h1 className="text-2xl sm:text-3xl font-semibold tracking-tight text-ink">
            Benchmark Diagnostic Tool
          </h1>
          <p className="text-sm leading-relaxed text-ink-secondary">
            Investigate why both the base model and existing adapter previously scored 0%. Retraining
            remains strictly locked until all 6 checks have status <span className="font-medium text-ink">Passed</span>{' '}
            with written evidence and a verified Python{' '}
            <code className="font-mono text-xs bg-surface-subtle px-1 py-0.5 rounded">diagnostic_report.json</code>{' '}
            passes the canonical benchmark harness 100%.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5 shrink-0">
          <input
            ref={fileRef}
            type="file"
            accept=".json"
            onChange={handleImportReport}
            className="hidden"
          />
          <button
            type="button"
            onClick={() => fileRef.current?.click()}
            className="min-h-[44px] inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-surface border border-border-hairline text-sm font-medium text-ink hover:bg-surface-subtle transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Upload className="w-4 h-4" />
            Import Report JSON
          </button>
          <button
            type="button"
            onClick={handleDownloadReport}
            className="min-h-[44px] inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-surface border border-border-hairline text-sm font-medium text-ink hover:bg-surface-subtle transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Download className="w-4 h-4" />
            Export v{DIAGNOSTIC_SCHEMA_VERSION} JSON
          </button>
          {gate.unlocked && (
            <button
              type="button"
              onClick={onOpenTrain}
              className="min-h-[44px] inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-accent text-white text-sm font-medium hover:bg-accent-hover transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              Proceed to Training Config
            </button>
          )}
        </div>
      </header>

      {importError && (
        <div className="rounded-xl bg-danger-soft border border-red-200 p-4 text-xs text-danger whitespace-pre-line">
          {importError}
        </div>
      )}

      {/* Strict Gate Summary */}
      <section className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-surface border border-border-hairline rounded-xl p-4">
          <div className="text-xs text-ink-muted">Checks passed</div>
          <div className="mt-1 text-2xl font-semibold text-ink tabular-nums">
            {gate.passedCount} / {state.diagnosticChecks.length}
          </div>
          <div className="mt-1 text-[11px] text-ink-muted">
            Marking reviewed does not unlock
          </div>
        </div>
        <div className="bg-surface border border-border-hairline rounded-xl p-4">
          <div className="text-xs text-ink-muted">Unresolved / pending</div>
          <div className={`mt-1 text-2xl font-semibold tabular-nums ${unresolvedCount > 0 ? 'text-danger' : 'text-ok'}`}>
            {unresolvedCount}
          </div>
          <div className="mt-1 text-[11px] text-ink-muted tabular-nums">
            {gate.issueCount} issue · {gate.failCount} fail · {gate.pendingCount} pending
          </div>
        </div>
        <div className="bg-surface border border-border-hairline rounded-xl p-4">
          <div className="text-xs text-ink-muted">Canonical harness report</div>
          <div className={`mt-1 text-base font-semibold ${gate.canonicalPassed ? 'text-ok' : 'text-danger'}`}>
            {state.importedDiagnosticReport
              ? `${state.importedDiagnosticReport.canonical_harness.passed}/${state.importedDiagnosticReport.canonical_harness.total} (${state.importedDiagnosticReport.overall_status})`
              : 'Not imported'}
          </div>
          <div className="mt-1 text-[11px] text-ink-muted truncate">
            {state.importedDiagnosticReport
              ? `Sandbox: ${state.importedDiagnosticReport.canonical_harness.sandbox_mode}`
              : 'Run scripts/diagnose_benchmark.py'}
          </div>
        </div>
        <div className="bg-surface border border-border-hairline rounded-xl p-4">
          <div className="text-xs text-ink-muted">Strict retraining gate</div>
          <div className={`mt-1 text-base font-semibold flex items-center gap-1.5 ${gate.unlocked ? 'text-ok' : 'text-danger'}`}>
            {!gate.unlocked && <Lock className="w-4 h-4 shrink-0" />}
            {gate.unlocked ? 'Unlocked (Verified PASS)' : 'LOCKED'}
          </div>
          <div className="mt-1 text-[11px] text-ink-muted">
            Enforced in UI & Python backend
          </div>
        </div>
      </section>

      {/* Active Gate Blocking Reasons */}
      {!gate.unlocked && (
        <section className="bg-danger-soft border border-red-200 rounded-xl p-4 sm:p-5 space-y-2">
          <div className="text-sm font-semibold text-ink">
            Why retraining is currently locked ({gate.reasons.length} requirement
            {gate.reasons.length === 1 ? '' : 's'} remaining)
          </div>
          <ul className="list-disc list-inside text-xs text-ink-secondary space-y-1">
            {gate.reasons.map((reason, idx) => (
              <li key={idx}>{reason}</li>
            ))}
          </ul>
        </section>
      )}

      {/* Imported Verified Report Details */}
      {state.importedDiagnosticReport && (
        <section className="bg-surface border border-border-hairline rounded-xl p-4 sm:p-5 flex flex-col sm:flex-row sm:items-start justify-between gap-4 text-xs">
          <div className="space-y-1.5 min-w-0">
            <div className="text-sm font-semibold text-ink">
              Imported Python diagnostic report (schema v{state.importedDiagnosticReport.schema_version})
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-x-6 gap-y-1 text-ink-secondary">
              <div>
                Base model: <code className="font-mono text-ink">{state.importedDiagnosticReport.base_model_id}</code>
              </div>
              <div>
                Protected adapter: <code className="font-mono text-ink">{state.importedDiagnosticReport.protected_adapter_id}</code>
              </div>
              <div>
                Dataset version: <code className="font-mono text-ink">{state.importedDiagnosticReport.dataset_version}</code>
              </div>
              <div>
                Benchmark version: <code className="font-mono text-ink">{state.importedDiagnosticReport.benchmark_version}</code>
              </div>
            </div>
            <div className="text-ink-muted break-all">
              Report dataset SHA-256:{' '}
              <code className="font-mono text-ink">
                {state.importedDiagnosticReport.dataset_fingerprint}
              </code>
            </div>
            {datasetFingerprint && (
              <div className="text-ink-muted break-all">
                Loaded browser dataset SHA-256:{' '}
                <code className="font-mono text-ink">{datasetFingerprint}</code>
              </div>
            )}
          </div>
          <button
            type="button"
            onClick={() => onImportDiagnosticReport(null)}
            className="min-h-[38px] inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-border-hairline text-xs text-ink-muted hover:text-danger hover:bg-danger-soft shrink-0 cursor-pointer"
          >
            <Trash2 className="w-3.5 h-3.5" />
            Remove report
          </button>
        </section>
      )}

      {/* Live Code Extractor & Syntax Inspector */}
      <section className="bg-surface border border-border-hairline rounded-xl p-5 sm:p-6 space-y-5">
        <div className="space-y-1">
          <h2 className="text-lg font-semibold text-ink">
            Live extraction & Python syntax inspector
          </h2>
          <p className="text-sm text-ink-secondary">
            Paste a raw output from your previous 0% benchmark run below to compare naive execution
            against fenced-block extraction and structural Python checks. For full{' '}
            <code className="font-mono text-xs bg-surface-subtle px-1 py-0.5 rounded">ast.parse()</code>{' '}
            and sandboxed assertions, run{' '}
            <code className="font-mono text-xs bg-surface-subtle px-1 py-0.5 rounded">
              python3 scripts/diagnose_benchmark.py
            </code>
            .
          </p>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
          <div className="space-y-2">
            <label htmlFor="diag-raw-output" className="block text-xs font-medium text-ink">
              Paste raw model completion
            </label>
            <textarea
              id="diag-raw-output"
              rows={9}
              value={state.diagnosticSampleOutput}
              onChange={(e) => onUpdateSampleOutput(e.target.value)}
              className="w-full rounded-lg border border-border-hairline bg-code-bg text-code-ink font-mono text-xs leading-relaxed p-3.5 resize-y"
              placeholder="Paste raw text returned by model.generate(...)..."
            />
            <div className="text-xs text-ink-muted">
              Detected extraction mode:{' '}
              <span className="font-mono text-ink">{extraction.extractionMethod}</span>
              {extraction.warnings.length > 0 && (
                <span> · {extraction.warnings.join(' ')}</span>
              )}
            </div>
          </div>

          <div className="space-y-3">
            <div className="flex items-center justify-between">
              <span className="text-xs font-medium text-ink">Extracted Python code</span>
              <span
                className={`text-xs font-medium ${robustSyntax.likelyValid ? 'text-ok' : 'text-danger'}`}
              >
                {robustSyntax.likelyValid
                  ? 'Structural check OK'
                  : `${robustSyntax.issues.length} issue(s) found`}
              </span>
            </div>
            <pre className="w-full min-h-[168px] max-h-[260px] overflow-auto rounded-lg bg-code-bg text-code-ink font-mono text-xs leading-relaxed p-3.5 whitespace-pre-wrap">
              {extraction.robustCode || '(No extractable code)'}
            </pre>

            <div className="space-y-1.5 text-xs">
              <div className="font-medium text-ink">
                Comparison: Naive raw execution vs Robust extraction
              </div>
              <div className="text-ink-secondary">
                Naive execution:{' '}
                <span className={naiveSyntax.likelyValid ? 'text-ok font-medium' : 'text-danger font-medium'}>
                  {naiveSyntax.likelyValid
                    ? 'Likely valid'
                    : `${naiveSyntax.issues.length} structural issue(s)`}
                </span>
                {naiveSyntax.issues[0] ? ` — ${naiveSyntax.issues[0]}` : ''}
              </div>
              {robustSyntax.issues.length > 0 ? (
                <ul className="list-disc list-inside text-danger space-y-0.5 pt-1">
                  {robustSyntax.issues.map((issue, idx) => (
                    <li key={idx}>{issue}</li>
                  ))}
                </ul>
              ) : (
                <div className="text-ok pt-1">
                  Extracted block contains a function definition, return statement, and balanced delimiters.
                </div>
              )}
            </div>
          </div>
        </div>
      </section>

      {/* Live ChatML Prompt Construction Inspector */}
      <section className="bg-surface border border-border-hairline rounded-xl p-5 sm:p-6 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div className="space-y-1">
            <h2 className="text-lg font-semibold text-ink">
              Qwen2.5 ChatML prompt construction check
            </h2>
            <p className="text-sm text-ink-secondary">
              Verify your evaluation script uses the exact same ChatML markers and system prompt as
              fine-tuning.
            </p>
          </div>
          <button
            type="button"
            onClick={handleCopyPrompt}
            className="min-h-[40px] inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-border-hairline text-xs font-medium text-ink hover:bg-surface-subtle transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            {copiedPrompt ? <Check className="w-3.5 h-3.5 text-ok" /> : <Copy className="w-3.5 h-3.5" />}
            {copiedPrompt ? 'Copied prompt' : 'Copy formatted prompt'}
          </button>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <div className="space-y-2">
            <label htmlFor="diag-prompt" className="block text-xs font-medium text-ink">
              Test benchmark instruction
            </label>
            <textarea
              id="diag-prompt"
              rows={5}
              value={state.diagnosticSamplePrompt}
              onChange={(e) => onUpdateSamplePrompt(e.target.value)}
              className="w-full rounded-lg border border-border-hairline bg-surface p-3 text-sm text-ink leading-relaxed resize-y"
            />
          </div>
          <div className="space-y-2">
            <span className="block text-xs font-medium text-ink">
              Exact prompt fed to tokenizer (matches apply_chat_template)
            </span>
            <pre className="w-full min-h-[124px] max-h-[200px] overflow-auto rounded-lg bg-code-bg text-code-ink font-mono text-xs leading-relaxed p-3 whitespace-pre-wrap">
              {chatmlPrompt}
            </pre>
          </div>
        </div>
      </section>

      {/* 6 Required Diagnostic Audit Items */}
      <section className="space-y-4">
        <div className="space-y-1">
          <h2 className="text-xl font-semibold text-ink">Six-point root-cause checklist</h2>
          <p className="text-sm text-ink-secondary">
            Every check must be verified as <span className="font-medium text-ok">Passed</span> with
            written evidence — marking items as Issue found or Failed keeps retraining strictly locked.
          </p>
        </div>

        <div className="bg-surface border border-border-hairline rounded-xl divide-y divide-border-hairline">
          {state.diagnosticChecks.map((check, idx) => (
            <div key={check.id} className="p-5 space-y-3">
              <div className="flex flex-col lg:flex-row lg:items-start justify-between gap-4">
                <div className="space-y-1.5 max-w-2xl">
                  <div className="flex items-center gap-2 text-xs text-ink-muted">
                    <span className="font-mono tabular-nums">0{idx + 1}</span>
                    <span aria-hidden="true">·</span>
                    {check.status === 'pass' && (
                      <span className="inline-flex items-center gap-1 text-ok font-medium">
                        <CheckCircle2 className="w-3.5 h-3.5" /> Passed
                      </span>
                    )}
                    {check.status === 'issue' && (
                      <span className="inline-flex items-center gap-1 text-warn font-medium">
                        <AlertTriangle className="w-3.5 h-3.5" /> Issue found (blocks training)
                      </span>
                    )}
                    {check.status === 'fail' && (
                      <span className="inline-flex items-center gap-1 text-danger font-medium">
                        <XCircle className="w-3.5 h-3.5" /> Failed (blocks training)
                      </span>
                    )}
                    {check.status === 'pending' && (
                      <span className="inline-flex items-center gap-1 text-ink-muted">
                        <Clock className="w-3.5 h-3.5" /> Pending verification
                      </span>
                    )}
                  </div>
                  <h3 className="text-base font-semibold text-ink">{check.title}</h3>
                  <p className="text-sm text-ink-secondary">{check.summary}</p>
                  <p className="text-xs text-ink-muted pt-1">
                    <span className="font-medium text-ink">Common 0% cause:</span>{' '}
                    {check.rootCauseHint}
                  </p>
                  <p className="text-xs text-ink-muted">
                    <span className="font-medium text-ink">Fix:</span> {check.remediation}
                  </p>
                </div>

                <div className="flex flex-wrap items-center gap-1 p-1 bg-canvas rounded-lg border border-border-hairline self-start shrink-0">
                  <button
                    type="button"
                    onClick={() => onUpdateCheck(check.id, { status: 'pending' })}
                    className={statusButtonClass(check.status, 'pending')}
                  >
                    Pending
                  </button>
                  <button
                    type="button"
                    onClick={() => onUpdateCheck(check.id, { status: 'issue' })}
                    className={statusButtonClass(check.status, 'issue')}
                  >
                    Issue
                  </button>
                  <button
                    type="button"
                    onClick={() => onUpdateCheck(check.id, { status: 'fail' })}
                    className={statusButtonClass(check.status, 'fail')}
                  >
                    Fail
                  </button>
                  <button
                    type="button"
                    onClick={() => onUpdateCheck(check.id, { status: 'pass' })}
                    className={statusButtonClass(check.status, 'pass')}
                  >
                    Passed
                  </button>
                </div>
              </div>

              <textarea
                rows={2}
                value={check.findings}
                onChange={(e) => onUpdateCheck(check.id, { findings: e.target.value })}
                placeholder="Required evidence when marked Passed: paste test output, row counts, or exact findings..."
                className="w-full rounded-lg border border-border-hairline bg-canvas/50 px-3 py-2 text-sm text-ink placeholder:text-ink-muted"
              />
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
