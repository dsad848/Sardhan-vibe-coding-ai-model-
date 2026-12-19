import { useMemo, useRef, useState } from 'react';
import { Upload, Lock, ShieldAlert, Trash2 } from 'lucide-react';
import { getBaseModel } from '../data/defaults';
import { estimateLoraVramGb } from '../lib/diagnosticEngine';
import { evaluateStrictDiagnosticGate } from '../lib/diagnosticSchema';
import { parseTrainingLogFile } from '../lib/importers';
import { FactoryState, ImportedTrainingRun, LoraConfig } from '../types/factory';

interface TrainViewProps {
  state: FactoryState;
  datasetFingerprint?: string;
  onUpdateLoraConfig: (patch: Partial<LoraConfig>) => void;
  onImportTrainingRun: (run: ImportedTrainingRun | null) => void;
  onNavigateDiagnose: () => void;
}

const ALL_MODULES = [
  'q_proj',
  'k_proj',
  'v_proj',
  'o_proj',
  'gate_proj',
  'up_proj',
  'down_proj',
];

function LossChart({ run }: { run: ImportedTrainingRun }) {
  const trainPts = run.points.filter((p) => typeof p.loss === 'number');
  const evalPts = run.points.filter((p) => typeof p.evalLoss === 'number');
  const allVals = [
    ...trainPts.map((p) => p.loss as number),
    ...evalPts.map((p) => p.evalLoss as number),
  ];

  if (allVals.length === 0) {
    return (
      <div className="p-8 text-center text-sm text-ink-muted">
        Uploaded log has steps, but no numeric loss or eval_loss fields.
      </div>
    );
  }

  const width = 680;
  const height = 230;
  const pad = { top: 20, right: 24, bottom: 32, left: 48 };
  const minStep = Math.min(...run.points.map((p) => p.step));
  const maxStep = Math.max(...run.points.map((p) => p.step), minStep + 1);
  const minLoss = Math.max(0, Math.min(...allVals) * 0.9);
  const maxLoss = Math.max(...allVals) * 1.05;
  const lossRange = Math.max(0.01, maxLoss - minLoss);

  const sx = (step: number) =>
    pad.left + ((step - minStep) / (maxStep - minStep)) * (width - pad.left - pad.right);
  const sy = (loss: number) =>
    pad.top + (1 - (loss - minLoss) / lossRange) * (height - pad.top - pad.bottom);

  const trainPath = trainPts
    .map((p, i) => `${i === 0 ? 'M' : 'L'} ${sx(p.step).toFixed(1)} ${sy(p.loss as number).toFixed(1)}`)
    .join(' ');
  const evalPath = evalPts
    .map((p, i) => `${i === 0 ? 'M' : 'L'} ${sx(p.step).toFixed(1)} ${sy(p.evalLoss as number).toFixed(1)}`)
    .join(' ');

  const ticks = [0, 0.25, 0.5, 0.75, 1].map((t) => minLoss + t * lossRange);

  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center gap-4 text-xs text-ink-secondary">
        <span className="inline-flex items-center gap-1.5">
          <span className="w-3 h-0.5 bg-accent inline-block" /> Training loss ({trainPts.length} pts)
        </span>
        {evalPts.length > 0 && (
          <span className="inline-flex items-center gap-1.5">
            <span className="w-3 h-0.5 bg-ok inline-block" /> Eval loss ({evalPts.length} pts)
          </span>
        )}
      </div>
      <div className="w-full overflow-x-auto">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="w-full max-w-full h-auto"
          role="img"
          aria-label="Training and evaluation loss curve from uploaded trainer_state.json"
        >
          {ticks.map((val, idx) => (
            <g key={idx}>
              <line
                x1={pad.left}
                x2={width - pad.right}
                y1={sy(val)}
                y2={sy(val)}
                stroke="#e2e6ec"
                strokeWidth="1"
              />
              <text
                x={pad.left - 8}
                y={sy(val) + 4}
                textAnchor="end"
                className="fill-slate-500 text-[10px] font-mono tabular-nums"
              >
                {val.toFixed(2)}
              </text>
            </g>
          ))}
          <text
            x={pad.left}
            y={height - 10}
            className="fill-slate-500 text-[10px] font-mono tabular-nums"
          >
            Step {minStep}
          </text>
          <text
            x={width - pad.right}
            y={height - 10}
            textAnchor="end"
            className="fill-slate-500 text-[10px] font-mono tabular-nums"
          >
            Step {maxStep}
          </text>
          {trainPath && (
            <path d={trainPath} fill="none" stroke="#1d4ed8" strokeWidth="2.2" strokeLinejoin="round" />
          )}
          {evalPath && (
            <path
              d={evalPath}
              fill="none"
              stroke="#047857"
              strokeWidth="2.2"
              strokeDasharray="4 3"
              strokeLinejoin="round"
            />
          )}
        </svg>
      </div>
    </div>
  );
}

export function TrainView({
  state,
  datasetFingerprint,
  onUpdateLoraConfig,
  onImportTrainingRun,
  onNavigateDiagnose,
}: TrainViewProps) {
  const fileRef = useRef<HTMLInputElement>(null);
  const [logError, setLogError] = useState('');

  const model = getBaseModel(state.baseModelId);
  const c = state.loraConfig;
  const gate = useMemo(
    () =>
      evaluateStrictDiagnosticGate(
        state,
        datasetFingerprint,
        c.datasetVersion
      ),
    [state, datasetFingerprint, c.datasetVersion]
  );

  const vram = useMemo(
    () =>
      estimateLoraVramGb({
        paramsB: model.paramsB,
        quantization: c.quantization,
        batchSize: c.batchSize,
        maxSeqLength: c.maxSeqLength,
        rank: c.rank,
        gradientCheckpointing: c.useGradientCheckpointing,
      }),
    [model.paramsB, c.quantization, c.batchSize, c.maxSeqLength, c.rank, c.useGradientCheckpointing]
  );

  const toggleModule = (mod: string) => {
    const exists = c.targetModules.includes(mod);
    if (exists && c.targetModules.length <= 1) return;
    onUpdateLoraConfig({
      targetModules: exists
        ? c.targetModules.filter((m) => m !== mod)
        : [...c.targetModules, mod],
    });
  };

  const handleLogUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    setLogError('');
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const text = await file.text();
      const parsed = parseTrainingLogFile(file.name, text);
      onImportTrainingRun(parsed);
    } catch (err) {
      setLogError((err as Error).message);
    }
    e.target.value = '';
  };

  return (
    <div className="space-y-8">
      <header className="space-y-2 border-b border-border-hairline pb-6 max-w-2xl">
        <p className="text-xs font-medium text-ink-muted">
          Stage 05 · PEFT / LoRA / TRL SFTTrainer · Auto-checkpoint & recovery
        </p>
        <h1 className="text-2xl sm:text-3xl font-semibold tracking-tight text-ink">
          LoRA Configuration & Training Logs
        </h1>
        <p className="text-sm leading-relaxed text-ink-secondary">
          Tune hyperparameters for <span className="font-mono text-ink">{model.label}</span> and
          export them directly into <code className="font-mono text-xs bg-surface-subtle px-1 py-0.5 rounded">configs/lora_config.yaml</code>.
          No training runs in the browser and no fake loss curves are generated.
        </p>
      </header>

      {/* Strict Diagnostic Gate Notice */}
      {!gate.unlocked && (
        <div className="rounded-xl bg-danger-soft border border-red-200 p-4 sm:p-5 flex flex-col sm:flex-row sm:items-start justify-between gap-4">
          <div className="flex items-start gap-3">
            <ShieldAlert className="w-5 h-5 text-danger shrink-0 mt-0.5" />
            <div className="space-y-1.5">
              <div className="text-sm font-semibold text-ink">
                Retraining strictly locked ({gate.reasons.length} gate requirement
                {gate.reasons.length === 1 ? '' : 's'} failed or incomplete)
              </div>
              <p className="text-xs text-ink-secondary">
                You may edit and export your LoRA config, but both this UI and{' '}
                <code className="font-mono">scripts/train_lora.py</code> refuse to train until every
                check passes with evidence and a matching verified{' '}
                <code className="font-mono">reports/diagnostic_report.json</code> is present.
              </p>
              <ul className="list-disc list-inside text-xs text-danger space-y-0.5">
                {gate.reasons.slice(0, 4).map((reason, idx) => (
                  <li key={idx}>{reason}</li>
                ))}
              </ul>
            </div>
          </div>
          <button
            type="button"
            onClick={onNavigateDiagnose}
            className="min-h-[42px] px-4 py-2 rounded-lg bg-surface border border-red-300 text-xs font-medium text-ink hover:bg-red-50 whitespace-nowrap shrink-0 cursor-pointer"
          >
            Go to Diagnostic
          </button>
        </div>
      )}

      {/* Configurator + Memory Estimate */}
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <div className="lg:col-span-8 bg-surface border border-border-hairline rounded-xl p-5 sm:p-6 space-y-6">
          <div className="grid grid-cols-2 sm:grid-cols-3 gap-4">
            <div>
              <label htmlFor="lora-r" className="block text-xs font-medium text-ink mb-1">
                LoRA rank (r)
              </label>
              <select
                id="lora-r"
                value={c.rank}
                onChange={(e) => onUpdateLoraConfig({ rank: Number(e.target.value) })}
                className="w-full min-h-[44px] rounded-lg border border-border-hairline bg-surface px-3 text-sm tabular-nums"
              >
                {[4, 8, 16, 32, 64].map((r) => (
                  <option key={r} value={r}>
                    {r}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label htmlFor="lora-alpha" className="block text-xs font-medium text-ink mb-1">
                LoRA alpha
              </label>
              <input
                id="lora-alpha"
                type="number"
                min={1}
                value={c.alpha}
                onChange={(e) => onUpdateLoraConfig({ alpha: Number(e.target.value) || 32 })}
                className="w-full min-h-[44px] rounded-lg border border-border-hairline px-3 text-sm tabular-nums"
              />
            </div>

            <div>
              <label htmlFor="lora-drop" className="block text-xs font-medium text-ink mb-1">
                Dropout
              </label>
              <input
                id="lora-drop"
                type="number"
                step={0.01}
                min={0}
                max={0.5}
                value={c.dropout}
                onChange={(e) => onUpdateLoraConfig({ dropout: Number(e.target.value) })}
                className="w-full min-h-[44px] rounded-lg border border-border-hairline px-3 text-sm tabular-nums"
              />
            </div>

            <div>
              <label htmlFor="lora-quant" className="block text-xs font-medium text-ink mb-1">
                Precision / Quantization
              </label>
              <select
                id="lora-quant"
                value={c.quantization}
                onChange={(e) =>
                  onUpdateLoraConfig({
                    quantization: e.target.value as LoraConfig['quantization'],
                  })
                }
                className="w-full min-h-[44px] rounded-lg border border-border-hairline bg-surface px-3 text-sm"
              >
                <option value="none_fp16">FP16 LoRA (best for T4/P100)</option>
                <option value="none_bf16">BF16 LoRA (Ampere+ GPUs)</option>
                <option value="4bit_nf4">4-bit NF4 QLoRA (lowest VRAM)</option>
              </select>
            </div>

            <div>
              <label htmlFor="lora-lr" className="block text-xs font-medium text-ink mb-1">
                Learning rate
              </label>
              <input
                id="lora-lr"
                type="number"
                step={0.00005}
                value={c.learningRate}
                onChange={(e) => onUpdateLoraConfig({ learningRate: Number(e.target.value) || 2e-4 })}
                className="w-full min-h-[44px] rounded-lg border border-border-hairline px-3 text-sm font-mono tabular-nums"
              />
            </div>

            <div>
              <label htmlFor="lora-sched" className="block text-xs font-medium text-ink mb-1">
                LR scheduler
              </label>
              <select
                id="lora-sched"
                value={c.lrScheduler}
                onChange={(e) =>
                  onUpdateLoraConfig({
                    lrScheduler: e.target.value as LoraConfig['lrScheduler'],
                  })
                }
                className="w-full min-h-[44px] rounded-lg border border-border-hairline bg-surface px-3 text-sm"
              >
                <option value="cosine">cosine</option>
                <option value="linear">linear</option>
                <option value="constant_with_warmup">constant_with_warmup</option>
              </select>
            </div>

            <div>
              <label htmlFor="lora-bs" className="block text-xs font-medium text-ink mb-1">
                Micro batch size
              </label>
              <input
                id="lora-bs"
                type="number"
                min={1}
                max={16}
                value={c.batchSize}
                onChange={(e) => onUpdateLoraConfig({ batchSize: Math.max(1, Number(e.target.value) || 1) })}
                className="w-full min-h-[44px] rounded-lg border border-border-hairline px-3 text-sm tabular-nums"
              />
            </div>

            <div>
              <label htmlFor="lora-ga" className="block text-xs font-medium text-ink mb-1">
                Grad accumulation
              </label>
              <input
                id="lora-ga"
                type="number"
                min={1}
                max={64}
                value={c.gradAccumSteps}
                onChange={(e) =>
                  onUpdateLoraConfig({ gradAccumSteps: Math.max(1, Number(e.target.value) || 1) })
                }
                className="w-full min-h-[44px] rounded-lg border border-border-hairline px-3 text-sm tabular-nums"
              />
            </div>

            <div>
              <label htmlFor="lora-ep" className="block text-xs font-medium text-ink mb-1">
                Epochs
              </label>
              <input
                id="lora-ep"
                type="number"
                min={1}
                max={10}
                step={0.5}
                value={c.epochs}
                onChange={(e) => onUpdateLoraConfig({ epochs: Math.max(0.5, Number(e.target.value) || 1) })}
                className="w-full min-h-[44px] rounded-lg border border-border-hairline px-3 text-sm tabular-nums"
              />
            </div>

            <div>
              <label htmlFor="lora-seq" className="block text-xs font-medium text-ink mb-1">
                Max sequence length
              </label>
              <select
                id="lora-seq"
                value={c.maxSeqLength}
                onChange={(e) => onUpdateLoraConfig({ maxSeqLength: Number(e.target.value) })}
                className="w-full min-h-[44px] rounded-lg border border-border-hairline bg-surface px-3 text-sm tabular-nums"
              >
                {[512, 1024, 1536, 2048, 4096].map((len) => (
                  <option key={len} value={len}>
                    {len}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label htmlFor="lora-save" className="block text-xs font-medium text-ink mb-1">
                Checkpoint save steps
              </label>
              <input
                id="lora-save"
                type="number"
                min={10}
                step={10}
                value={c.saveSteps}
                onChange={(e) => onUpdateLoraConfig({ saveSteps: Math.max(10, Number(e.target.value) || 50) })}
                className="w-full min-h-[44px] rounded-lg border border-border-hairline px-3 text-sm tabular-nums"
              />
            </div>

            <div>
              <label htmlFor="lora-keep" className="block text-xs font-medium text-ink mb-1">
                Max saved checkpoints
              </label>
              <input
                id="lora-keep"
                type="number"
                min={1}
                max={10}
                value={c.saveTotalLimit}
                onChange={(e) =>
                  onUpdateLoraConfig({ saveTotalLimit: Math.max(1, Number(e.target.value) || 3) })
                }
                className="w-full min-h-[44px] rounded-lg border border-border-hairline px-3 text-sm tabular-nums"
              />
            </div>

            <div className="col-span-2 sm:col-span-3">
              <label htmlFor="lora-dsv" className="block text-xs font-medium text-ink mb-1">
                Dataset version identifier (must match diagnostic_report.json)
              </label>
              <input
                id="lora-dsv"
                type="text"
                value={c.datasetVersion}
                onChange={(e) => onUpdateLoraConfig({ datasetVersion: e.target.value.trim() || 'dataset-v1.0.0' })}
                className="w-full min-h-[44px] rounded-lg border border-border-hairline px-3 text-sm font-mono text-ink"
                placeholder="dataset-v1.0.0"
              />
            </div>
          </div>

          {/* Target Modules */}
          <div className="space-y-2 pt-3 border-t border-border-hairline">
            <div className="text-xs font-medium text-ink">Target projection modules</div>
            <div className="flex flex-wrap gap-2">
              {ALL_MODULES.map((mod) => {
                const active = c.targetModules.includes(mod);
                return (
                  <button
                    key={mod}
                    type="button"
                    onClick={() => toggleModule(mod)}
                    className={`min-h-[38px] px-3 py-1.5 rounded-lg text-xs font-mono cursor-pointer transition-colors ${
                      active
                        ? 'bg-accent text-white'
                        : 'bg-canvas text-ink-secondary border border-border-hairline hover:text-ink'
                    }`}
                  >
                    {mod}
                  </button>
                );
              })}
            </div>
          </div>

          {/* Checkpoints & Recovery Toggles */}
          <div className="flex flex-col sm:flex-row gap-4 pt-3 border-t border-border-hairline text-sm">
            <label className="flex items-center gap-2.5 min-h-[36px] cursor-pointer text-ink-secondary">
              <input
                type="checkbox"
                checked={c.resumeFromCheckpoint}
                onChange={(e) => onUpdateLoraConfig({ resumeFromCheckpoint: e.target.checked })}
                className="w-4 h-4 accent-accent rounded"
              />
              Auto-resume from latest checkpoint
            </label>
            <label className="flex items-center gap-2.5 min-h-[36px] cursor-pointer text-ink-secondary">
              <input
                type="checkbox"
                checked={c.useGradientCheckpointing}
                onChange={(e) =>
                  onUpdateLoraConfig({ useGradientCheckpointing: e.target.checked })
                }
                className="w-4 h-4 accent-accent rounded"
              />
              Gradient checkpointing (saves VRAM)
            </label>
          </div>
        </div>

        {/* Transparent Estimate Panel */}
        <div className="lg:col-span-4 space-y-4">
          <div className="bg-surface border border-border-hairline rounded-xl p-5 space-y-4">
            <div className="space-y-0.5">
              <div className="text-xs text-ink-muted">Formula estimate (not measured GPU telemetry)</div>
              <h2 className="text-base font-semibold text-ink">Estimated VRAM budget</h2>
            </div>

            <div className="space-y-2 text-xs">
              <div className="flex justify-between">
                <span className="text-ink-secondary">Base model weights</span>
                <span className="font-mono tabular-nums text-ink">{vram.baseWeightGb} GB</span>
              </div>
              <div className="flex justify-between">
                <span className="text-ink-secondary">LoRA + optimizer states</span>
                <span className="font-mono tabular-nums text-ink">{vram.adapterAndOptimGb} GB</span>
              </div>
              <div className="flex justify-between">
                <span className="text-ink-secondary">Activations</span>
                <span className="font-mono tabular-nums text-ink">{vram.activationGb} GB</span>
              </div>
              <div className="flex justify-between">
                <span className="text-ink-secondary">CUDA / framework overhead</span>
                <span className="font-mono tabular-nums text-ink">{vram.cudaOverheadGb} GB</span>
              </div>
              <div className="flex justify-between pt-2 border-t border-border-hairline text-sm font-semibold">
                <span className="text-ink">Total estimated</span>
                <span className={`font-mono tabular-nums ${vram.fitsT4 ? 'text-ok' : 'text-danger'}`}>
                  ~{vram.totalGb} GB
                </span>
              </div>
            </div>

            <div className="text-xs text-ink-muted">
              {vram.fitsT4
                ? 'Estimated to fit inside a 16 GB free T4/P100 GPU with headroom.'
                : 'May exceed 16 GB VRAM. Enable 4-bit QLoRA, lower batch size, or shorten max_seq_length.'}
            </div>
            <div className="text-xs text-ink-secondary pt-2 border-t border-border-hairline tabular-nums">
              Effective batch size: <span className="font-mono text-ink font-medium">{c.batchSize * c.gradAccumSteps}</span>
            </div>
          </div>

          <div className="bg-surface border border-border-hairline rounded-xl p-5 space-y-2 text-xs">
            <div className="flex items-center gap-1.5 font-medium text-ok">
              <Lock className="w-3.5 h-3.5" />
              Output isolation active
            </div>
            <div className="text-ink-secondary">
              Writes only to <code className="font-mono text-ink">{c.outputDir}</code>. Refuses to
              touch <code className="font-mono text-ink">{state.protectedAdapter.pathOrRepo}</code>.
            </div>
          </div>
        </div>
      </section>

      {/* Real Training Log & Loss Graph */}
      <section className="bg-surface border border-border-hairline rounded-xl p-5 sm:p-6 space-y-5">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div className="space-y-1">
            <h2 className="text-lg font-semibold text-ink">Training logs & loss graph</h2>
            <p className="text-xs text-ink-secondary">
              Import a real <code className="font-mono">trainer_state.json</code> or CSV log
              produced by <code className="font-mono">scripts/train_lora.py</code>.
            </p>
          </div>
          <div className="flex items-center gap-2 shrink-0">
            <input
              ref={fileRef}
              type="file"
              accept=".json,.csv"
              onChange={handleLogUpload}
              className="hidden"
            />
            <button
              type="button"
              onClick={() => fileRef.current?.click()}
              className="min-h-[42px] inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-accent text-white text-xs font-medium hover:bg-accent-hover transition-colors whitespace-nowrap cursor-pointer"
            >
              <Upload className="w-4 h-4" />
              Import trainer_state.json / CSV
            </button>
            {state.importedTrainingRun && (
              <button
                type="button"
                onClick={() => onImportTrainingRun(null)}
                aria-label="Remove imported training log"
                className="min-h-[42px] min-w-[42px] inline-flex items-center justify-center rounded-lg border border-border-hairline text-ink-secondary hover:text-danger hover:bg-danger-soft cursor-pointer"
              >
                <Trash2 className="w-4 h-4" />
              </button>
            )}
          </div>
        </div>

        {logError && (
          <div className="rounded-lg bg-danger-soft border border-red-200 p-3 text-xs text-danger">
            {logError}
          </div>
        )}

        {!state.importedTrainingRun ? (
          <div className="rounded-lg bg-canvas border border-border-hairline p-10 text-center space-y-1.5">
            <div className="text-sm font-medium text-ink">No verified training run uploaded yet</div>
            <p className="text-xs text-ink-muted max-w-md mx-auto">
              To avoid misleading metrics, loss graphs remain empty until you import real log
              output from an executed training run.
            </p>
          </div>
        ) : (
          <div className="space-y-5">
            <div className="grid grid-cols-2 lg:grid-cols-4 gap-4 text-xs">
              <div>
                <div className="text-ink-muted">Log file</div>
                <div className="mt-0.5 font-mono text-ink truncate">
                  {state.importedTrainingRun.fileName}
                </div>
              </div>
              <div>
                <div className="text-ink-muted">Total steps</div>
                <div className="mt-0.5 text-base font-semibold text-ink tabular-nums">
                  {state.importedTrainingRun.totalSteps}
                </div>
              </div>
              <div>
                <div className="text-ink-muted">Final train loss</div>
                <div className="mt-0.5 text-base font-semibold text-ink tabular-nums">
                  {state.importedTrainingRun.finalTrainLoss?.toFixed(4) ?? '—'}
                </div>
              </div>
              <div>
                <div className="text-ink-muted">Best eval loss</div>
                <div className="mt-0.5 text-base font-semibold text-ok tabular-nums">
                  {state.importedTrainingRun.bestEvalLoss?.toFixed(4) ?? '—'}
                </div>
              </div>
            </div>

            <LossChart run={state.importedTrainingRun} />

            {state.importedTrainingRun.bestCheckpoint && (
              <div className="text-xs text-ink-secondary">
                Best checkpoint:{' '}
                <code className="font-mono text-ink">
                  {state.importedTrainingRun.bestCheckpoint}
                </code>
              </div>
            )}
          </div>
        )}
      </section>
    </div>
  );
}
