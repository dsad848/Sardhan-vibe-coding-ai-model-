import { ArrowRight, Check, Lock, ShieldAlert, Download } from 'lucide-react';
import { getBaseModel } from '../data/defaults';
import { evaluateStrictDiagnosticGate } from '../lib/diagnosticSchema';
import { FactoryState, PreparedDatasetResult, TabId } from '../types/factory';

interface OverviewViewProps {
  state: FactoryState;
  preparedDataset: PreparedDatasetResult | null;
  repoFileCount: number;
  onNavigate: (tab: TabId) => void;
  onExportZip: () => void;
  exporting: boolean;
}

export function OverviewView({
  state,
  preparedDataset,
  repoFileCount,
  onNavigate,
  onExportZip,
  exporting,
}: OverviewViewProps) {
  const model = getBaseModel(state.baseModelId);
  const gate = evaluateStrictDiagnosticGate(
    state,
    preparedDataset?.datasetFingerprint,
    state.loraConfig.datasetVersion
  );

  const diagTotal = state.diagnosticChecks.length;
  const verifiedCompute = state.verifiedComputeReport;
  const realDatasetCount =
    preparedDataset && !preparedDataset.isSampleFixture ? preparedDataset.cleanedRows.length : 0;

  const computeStageLabel = verifiedCompute
    ? verifiedCompute.training_compatible
      ? `Verified GPU (${verifiedCompute.gpu_name ?? 'CUDA'})`
      : 'Checked: no compatible CUDA GPU'
    : 'Not verified on target host';

  const computeTone: 'ok' | 'warn' | 'muted' | 'danger' = verifiedCompute
    ? verifiedCompute.training_compatible
      ? 'ok'
      : 'warn'
    : 'muted';

  const stages: Array<{
    number: string;
    title: string;
    tab: TabId;
    statusLabel: string;
    tone: 'ok' | 'warn' | 'muted' | 'danger';
    detail: string;
    actionLabel: string;
  }> = [
    {
      number: '01',
      title: 'Benchmark diagnostic (strict gate)',
      tab: 'diagnose',
      statusLabel: gate.unlocked
        ? 'Verified PASS — unlocked'
        : `LOCKED (${gate.passedCount}/${diagTotal} passed)`,
      tone: gate.unlocked ? 'ok' : 'danger',
      detail:
        'Audit dataset formatting, ChatML prompt construction, code extraction, syntax checks, canonical unit-test harness, and adapter compatibility. Marking issues does not unlock retraining.',
      actionLabel: gate.unlocked ? 'View report' : 'Run diagnostic',
    },
    {
      number: '02',
      title: 'Model & protected artifact lock',
      tab: 'models',
      statusLabel: state.protectedAdapter.locked ? 'Protected (read-only)' : 'Check lock',
      tone: state.protectedAdapter.locked ? 'ok' : 'danger',
      detail: `Base model ${model.label} (${model.license}). Existing adapter ${state.protectedAdapter.name} stays separate and permanently read-only.`,
      actionLabel: 'Inspect artifacts',
    },
    {
      number: '03',
      title: 'Dataset preparation & split',
      tab: 'dataset',
      statusLabel:
        realDatasetCount > 0
          ? `${realDatasetCount} rows ready`
          : preparedDataset?.isSampleFixture
            ? 'Sample fixture only'
            : 'No real dataset',
      tone: realDatasetCount > 0 ? 'ok' : 'muted',
      detail:
        'Upload JSONL, JSON, or CSV coding examples. Clean, deduplicate, validate code fences, convert to ChatML, compute SHA-256 fingerprint, and build a seeded train/val split.',
      actionLabel: 'Open dataset lab',
    },
    {
      number: '04',
      title: 'Free compute eligibility',
      tab: 'compute',
      statusLabel: computeStageLabel,
      tone: computeTone,
      detail:
        'Separates browser device detection, provider info, verified free GPU reports (check_compute.py), and actual training execution. No Google Colab or paid APIs.',
      actionLabel: 'Check compute',
    },
    {
      number: '05',
      title: 'LoRA training package & logs',
      tab: 'train',
      statusLabel: state.importedTrainingRun
        ? `Imported (${state.importedTrainingRun.totalSteps} steps)`
        : gate.unlocked
          ? 'Ready to train on verified GPU'
          : 'Locked by diagnostic gate',
      tone: state.importedTrainingRun ? 'ok' : gate.unlocked ? 'warn' : 'danger',
      detail:
        'Configure PEFT/LoRA + TRL SFTTrainer with automatic checkpoint recovery and run_manifest.json. Import real trainer_state.json logs to plot verified loss curves.',
      actionLabel: 'Configure LoRA',
    },
    {
      number: '06',
      title: 'Evaluation, comparison & Hub export',
      tab: 'evaluate',
      statusLabel: state.importedEvalReports.candidate_adapter
        ? `Pass@1 ${state.importedEvalReports.candidate_adapter.passAt1}%`
        : 'Not run yet',
      tone: state.importedEvalReports.candidate_adapter ? 'ok' : 'muted',
      detail:
        'Compare base model, existing adapter, and new candidate adapter with full error breakdowns and sandbox status. Publishing to Hugging Face requires explicit approval.',
      actionLabel: 'Open evaluation',
    },
  ];

  const toneClass = (tone: 'ok' | 'warn' | 'muted' | 'danger') => {
    if (tone === 'ok') return 'text-ok';
    if (tone === 'warn') return 'text-warn';
    if (tone === 'danger') return 'text-danger';
    return 'text-ink-muted';
  };

  return (
    <div className="space-y-8">
      {/* Opening Header */}
      <section className="flex flex-col gap-5 lg:flex-row lg:items-end lg:justify-between border-b border-border-hairline pb-7">
        <div className="space-y-2.5 max-w-2xl">
          <p className="text-xs font-medium text-ink-muted">
            Open-source fine-tuning workbench · No Google Colab · No paid APIs
          </p>
          <h1 className="text-3xl sm:text-4xl font-semibold tracking-tight text-ink">
            Sardhan AI Factory
          </h1>
          <p className="text-[15px] leading-relaxed text-ink-secondary">
            Diagnose why prior coding benchmarks scored 0%, prepare clean fingerprinted ChatML
            datasets, verify free GPU eligibility, and export a hardened PyTorch, PEFT, TRL, and
            Gradio repository from desktop or Android.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3 shrink-0">
          <button
            type="button"
            onClick={() => onNavigate(gate.unlocked ? 'dataset' : 'diagnose')}
            className="min-h-[44px] inline-flex items-center gap-2 px-5 py-2.5 rounded-lg bg-accent text-white text-sm font-medium hover:bg-accent-hover transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            {gate.unlocked ? 'Continue to Dataset Lab' : 'Open 0% Diagnostic'}
            <ArrowRight className="w-4 h-4" />
          </button>
          <button
            type="button"
            onClick={onExportZip}
            disabled={exporting}
            className="min-h-[44px] inline-flex items-center gap-2 px-4 py-2.5 rounded-lg bg-surface border border-border-hairline text-ink text-sm font-medium hover:bg-surface-subtle transition-colors whitespace-nowrap shrink-0 cursor-pointer disabled:opacity-60"
          >
            <Download className="w-4 h-4" />
            {exporting ? 'Packing ZIP...' : 'Download Repo (.zip)'}
          </button>
        </div>
      </section>

      {/* Honest Snapshot Strip */}
      <section className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="bg-surface border border-border-hairline rounded-xl p-4 sm:p-5">
          <div className="text-xs text-ink-muted">Initial base model</div>
          <div className="mt-1.5 text-sm sm:text-base font-semibold text-ink leading-snug">
            {model.label}
          </div>
          <div className="mt-1 text-xs text-ink-muted tabular-nums">
            {model.paramsB}B params · {model.license}
          </div>
        </div>

        <div className="bg-surface border border-border-hairline rounded-xl p-4 sm:p-5">
          <div className="text-xs text-ink-muted">Existing adapter</div>
          <div className="mt-1.5 text-sm sm:text-base font-semibold text-ink flex items-center gap-1.5">
            <Lock className="w-3.5 h-3.5 text-ok shrink-0" />
            <span className="truncate">{state.protectedAdapter.name}</span>
          </div>
          <div className="mt-1 text-xs text-ok">Read-only · never overwritten</div>
        </div>

        <div className="bg-surface border border-border-hairline rounded-xl p-4 sm:p-5">
          <div className="text-xs text-ink-muted">Strict diagnostic gate</div>
          <div className="mt-1.5 text-xl font-semibold text-ink tabular-nums">
            {gate.passedCount} / {diagTotal}
          </div>
          <div className={`mt-1 text-xs ${gate.unlocked ? 'text-ok' : 'text-danger'}`}>
            {gate.unlocked ? 'Verified PASS — unlocked' : 'Locked until all 6 pass'}
          </div>
        </div>

        <div className="bg-surface border border-border-hairline rounded-xl p-4 sm:p-5">
          <div className="text-xs text-ink-muted">Verified training run</div>
          <div className="mt-1.5 text-xl font-semibold text-ink tabular-nums">
            {state.importedTrainingRun ? 'Imported' : 'None'}
          </div>
          <div className="mt-1 text-xs text-ink-muted">
            {state.importedTrainingRun
              ? `${state.importedTrainingRun.totalSteps} steps logged`
              : 'No fabricated metrics shown'}
          </div>
        </div>
      </section>

      {/* Diagnostic Gate Notice */}
      {!gate.unlocked && (
        <section className="bg-warn-soft border border-amber-200 rounded-xl p-4 sm:p-5 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div className="flex items-start gap-3">
            <ShieldAlert className="w-5 h-5 text-warn shrink-0 mt-0.5" />
            <div className="space-y-1">
              <h2 className="text-sm font-semibold text-ink">
                Retraining gate locked ({gate.reasons.length} requirement
                {gate.reasons.length === 1 ? '' : 's'} remaining)
              </h2>
              <p className="text-sm text-ink-secondary">
                Both the base model and existing adapter previously scored 0%. All 6 checks must
                genuinely pass with written evidence and a matching verified{' '}
                <code className="font-mono text-xs">diagnostic_report.json</code> before training.
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('diagnose')}
            className="min-h-[44px] px-4 py-2 rounded-lg bg-surface border border-amber-300 text-ink text-sm font-medium hover:bg-amber-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            Inspect 6 checks
          </button>
        </section>
      )}

      {/* Staged Pipeline List */}
      <section className="space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-baseline sm:justify-between gap-1">
          <h2 className="text-xl font-semibold text-ink">Staged engineering workflow</h2>
          <p className="text-xs text-ink-muted">
            Every stage produces real downloadable artifacts or verified local checks.
          </p>
        </div>

        <div className="bg-surface border border-border-hairline rounded-xl divide-y divide-border-hairline">
          {stages.map((stage) => (
            <div
              key={stage.number}
              className="p-4 sm:p-5 flex flex-col md:flex-row md:items-center justify-between gap-4 hover:bg-canvas/60 transition-colors"
            >
              <div className="space-y-1.5 max-w-2xl">
                <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1 text-xs">
                  <span className="font-mono text-ink-muted tabular-nums">{stage.number}</span>
                  <span aria-hidden="true" className="text-border-hairline">·</span>
                  <span className={`font-medium ${toneClass(stage.tone)}`}>{stage.statusLabel}</span>
                </div>
                <h3 className="text-base font-semibold text-ink">{stage.title}</h3>
                <p className="text-sm text-ink-secondary leading-relaxed">{stage.detail}</p>
              </div>

              <button
                type="button"
                onClick={() => onNavigate(stage.tab)}
                className="min-h-[44px] inline-flex items-center justify-center gap-1.5 px-4 py-2 rounded-lg border border-border-hairline bg-surface text-sm font-medium text-ink hover:bg-surface-subtle transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                {stage.tone === 'ok' && <Check className="w-4 h-4 text-ok" />}
                {stage.actionLabel}
              </button>
            </div>
          ))}
        </div>
      </section>

      {/* Quick utility links */}
      <section className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <button
          type="button"
          onClick={() => onNavigate('chat')}
          className="text-left bg-surface border border-border-hairline rounded-xl p-5 hover:bg-canvas/60 transition-colors cursor-pointer"
        >
          <div className="text-xs text-ink-muted">Live test & prompt inspector</div>
          <div className="mt-1 text-base font-semibold text-ink">Coding chat test</div>
          <p className="mt-1.5 text-sm text-ink-secondary">
            Connect to a real running Gradio Space URL or inspect exact Qwen2.5 ChatML prompts offline.
            Zero simulated AI replies.
          </p>
        </button>

        <button
          type="button"
          onClick={() => onNavigate('files')}
          className="text-left bg-surface border border-border-hairline rounded-xl p-5 hover:bg-canvas/60 transition-colors cursor-pointer"
        >
          <div className="text-xs text-ink-muted tabular-nums">
            {repoFileCount} generated repository files
          </div>
          <div className="mt-1 text-base font-semibold text-ink">Project source & Android docs</div>
          <p className="mt-1.5 text-sm text-ink-secondary">
            Inspect every Python script, JSON Schema, YAML config, Gradio app, security test, GitHub
            Actions CI, and Termux setup guide before downloading.
          </p>
        </button>
      </section>
    </div>
  );
}
