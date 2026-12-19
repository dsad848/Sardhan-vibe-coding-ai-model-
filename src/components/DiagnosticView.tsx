import { useMemo, useState } from 'react';
import { CheckCircle2, AlertTriangle, Clock, Download, Copy, Check } from 'lucide-react';
import {
  buildQwenChatMLPrompt,
  extractGeneratedPython,
  inspectPythonStructure,
} from '../lib/diagnosticEngine';
import { triggerTextDownload } from '../lib/importers';
import { CheckStatus, DiagnosticCheckItem, FactoryState } from '../types/factory';

interface DiagnosticViewProps {
  state: FactoryState;
  onUpdateCheck: (id: DiagnosticCheckItem['id'], patch: Partial<DiagnosticCheckItem>) => void;
  onUpdateSamplePrompt: (val: string) => void;
  onUpdateSampleOutput: (val: string) => void;
  onOpenTrain: () => void;
}

export function DiagnosticView({
  state,
  onUpdateCheck,
  onUpdateSamplePrompt,
  onUpdateSampleOutput,
  onOpenTrain,
}: DiagnosticViewProps) {
  const [copiedPrompt, setCopiedPrompt] = useState(false);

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

  const reviewedCount = state.diagnosticChecks.filter((c) => c.status !== 'pending').length;
  const issueCount = state.diagnosticChecks.filter((c) => c.status === 'issue').length;
  const allReviewed = reviewedCount === state.diagnosticChecks.length;

  const handleDownloadReport = () => {
    const payload = {
      generated_at: new Date().toISOString(),
      base_model: state.baseModelId,
      protected_adapter: state.protectedAdapter.pathOrRepo,
      all_checks_reviewed: allReviewed,
      issue_count: issueCount,
      checks: state.diagnosticChecks.map((c) => ({
        id: c.id,
        title: c.title,
        status: c.status,
        findings: c.findings,
      })),
      live_extractor_probe: {
        extraction_method: extraction.extractionMethod,
        warnings: extraction.warnings,
        naive_syntax_issues: naiveSyntax.issues,
        robust_syntax_issues: robustSyntax.issues,
      },
    };
    triggerTextDownload(
      'diagnostic_report_browser.json',
      JSON.stringify(payload, null, 2),
      'application/json'
    );
  };

  const handleCopyPrompt = async () => {
    await navigator.clipboard.writeText(chatmlPrompt);
    setCopiedPrompt(true);
    setTimeout(() => setCopiedPrompt(false), 1800);
  };

  const statusButtonClass = (current: CheckStatus, target: CheckStatus) => {
    const active = current === target;
    if (!active) {
      return 'min-h-[40px] px-3 py-1.5 text-xs font-medium rounded-md text-ink-secondary hover:text-ink hover:bg-surface-subtle transition-colors whitespace-nowrap shrink-0 cursor-pointer';
    }
    if (target === 'pass') {
      return 'min-h-[40px] px-3 py-1.5 text-xs font-medium rounded-md bg-ok-soft text-ok border border-emerald-200 whitespace-nowrap shrink-0 cursor-pointer';
    }
    if (target === 'issue') {
      return 'min-h-[40px] px-3 py-1.5 text-xs font-medium rounded-md bg-danger-soft text-danger border border-red-200 whitespace-nowrap shrink-0 cursor-pointer';
    }
    return 'min-h-[40px] px-3 py-1.5 text-xs font-medium rounded-md bg-surface text-ink border border-border-hairline shadow-sm whitespace-nowrap shrink-0 cursor-pointer';
  };

  return (
    <div className="space-y-8">
      <header className="flex flex-col gap-4 md:flex-row md:items-end md:justify-between border-b border-border-hairline pb-6">
        <div className="space-y-2 max-w-2xl">
          <p className="text-xs font-medium text-ink-muted">
            Stage 01 · Required before any new LoRA training run
          </p>
          <h1 className="text-2xl sm:text-3xl font-semibold tracking-tight text-ink">
            Benchmark Diagnostic Tool
          </h1>
          <p className="text-sm leading-relaxed text-ink-secondary">
            Investigate why both the base model and existing adapter previously scored 0%. Test raw
            model output extraction and ChatML prompt construction live, then record findings across
            all 6 diagnostic checks.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3 shrink-0">
          <button
            type="button"
            onClick={handleDownloadReport}
            className="min-h-[44px] inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-surface border border-border-hairline text-sm font-medium text-ink hover:bg-surface-subtle transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Download className="w-4 h-4" />
            Export Report JSON
          </button>
          {allReviewed && (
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

      {/* Progress Summary */}
      <section className="grid grid-cols-1 sm:grid-cols-3 gap-4">
        <div className="bg-surface border border-border-hairline rounded-xl p-4">
          <div className="text-xs text-ink-muted">Checks reviewed</div>
          <div className="mt-1 text-2xl font-semibold text-ink tabular-nums">
            {reviewedCount} / {state.diagnosticChecks.length}
          </div>
        </div>
        <div className="bg-surface border border-border-hairline rounded-xl p-4">
          <div className="text-xs text-ink-muted">Issues flagged</div>
          <div className={`mt-1 text-2xl font-semibold tabular-nums ${issueCount > 0 ? 'text-danger' : 'text-ink'}`}>
            {issueCount}
          </div>
        </div>
        <div className="bg-surface border border-border-hairline rounded-xl p-4">
          <div className="text-xs text-ink-muted">Retraining gate</div>
          <div className={`mt-1 text-base font-semibold ${allReviewed ? 'text-ok' : 'text-warn'}`}>
            {allReviewed ? 'Unlocked (findings recorded)' : 'Locked until all 6 reviewed'}
          </div>
        </div>
      </section>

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
            and subprocess assertions, run <code className="font-mono text-xs bg-surface-subtle px-1 py-0.5 rounded">scripts/diagnose_benchmark.py</code>.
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
            Mark each item after checking your previous scripts or running{' '}
            <code className="font-mono text-xs bg-surface-subtle px-1 py-0.5 rounded">
              python scripts/diagnose_benchmark.py
            </code>
            .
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
                        <CheckCircle2 className="w-3.5 h-3.5" /> Verified OK
                      </span>
                    )}
                    {check.status === 'issue' && (
                      <span className="inline-flex items-center gap-1 text-danger font-medium">
                        <AlertTriangle className="w-3.5 h-3.5" /> Root-cause issue found
                      </span>
                    )}
                    {check.status === 'pending' && (
                      <span className="inline-flex items-center gap-1 text-ink-muted">
                        <Clock className="w-3.5 h-3.5" /> Pending review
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

                <div className="flex items-center gap-1 p-1 bg-canvas rounded-lg border border-border-hairline self-start shrink-0">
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
                    Issue found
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
                placeholder="Record exact findings from your previous benchmark logs or scripts..."
                className="w-full rounded-lg border border-border-hairline bg-canvas/50 px-3 py-2 text-sm text-ink placeholder:text-ink-muted"
              />
            </div>
          ))}
        </div>
      </section>
    </div>
  );
}
