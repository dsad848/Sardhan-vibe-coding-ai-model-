import { Lock, Check, ShieldAlert } from 'lucide-react';
import { BASE_MODELS } from '../data/defaults';
import { isProtectedArtifactConflict } from '../lib/diagnosticSchema';
import { FactoryState, PROTECTED_ADAPTER_ID } from '../types/factory';

interface ModelsViewProps {
  state: FactoryState;
  onSelectBaseModel: (modelId: string) => void;
  onUpdateProtectedAdapter: (patch: Partial<FactoryState['protectedAdapter']>) => void;
  onUpdateCandidateName: (name: string) => void;
}

export function ModelsView({
  state,
  onSelectBaseModel,
  onUpdateProtectedAdapter,
  onUpdateCandidateName,
}: ModelsViewProps) {
  const protectedTerms = [
    PROTECTED_ADAPTER_ID,
    state.protectedAdapter.name,
    state.protectedAdapter.pathOrRepo,
  ];
  const nameConflict =
    isProtectedArtifactConflict(state.loraConfig.candidateAdapterName, protectedTerms) ||
    isProtectedArtifactConflict(state.loraConfig.outputDir, protectedTerms);

  return (
    <div className="space-y-8">
      <header className="space-y-2 border-b border-border-hairline pb-6 max-w-2xl">
        <p className="text-xs font-medium text-ink-muted">
          Stage 02 · Fine-tuning only (not training from scratch)
        </p>
        <h1 className="text-2xl sm:text-3xl font-semibold tracking-tight text-ink">
          Base Model & Artifact Registry
        </h1>
        <p className="text-sm leading-relaxed text-ink-secondary">
          Select an open-source coding base model after checking license and memory fit, and keep
          your existing <code className="font-mono text-xs bg-surface-subtle px-1 py-0.5 rounded">{PROTECTED_ADAPTER_ID}</code>{' '}
          adapter permanently isolated and read-only.
        </p>
      </header>

      {/* Base Model Selection */}
      <section className="space-y-4">
        <h2 className="text-lg font-semibold text-ink">Open-source base models</h2>
        <div className="bg-surface border border-border-hairline rounded-xl divide-y divide-border-hairline">
          {BASE_MODELS.map((model) => {
            const selected = state.baseModelId === model.id;
            return (
              <div
                key={model.id}
                className={`p-5 flex flex-col md:flex-row md:items-center justify-between gap-4 transition-colors ${
                  selected ? 'bg-accent-soft/50' : 'hover:bg-canvas/50'
                }`}
              >
                <div className="space-y-1.5 max-w-2xl">
                  <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1 text-xs text-ink-muted">
                    <span className="font-mono text-ink">{model.id}</span>
                    <span aria-hidden="true">·</span>
                    <span>{model.license}</span>
                    <span aria-hidden="true">·</span>
                    <span className="tabular-nums">{model.paramsB}B params</span>
                    <span aria-hidden="true">·</span>
                    <span className="tabular-nums">
                      {(model.contextLength / 1024).toFixed(0)}k context
                    </span>
                    {model.recommended && (
                      <>
                        <span aria-hidden="true">·</span>
                        <span className="text-accent font-medium">Recommended initial model</span>
                      </>
                    )}
                  </div>
                  <h3 className="text-base font-semibold text-ink">{model.label}</h3>
                  <p className="text-sm text-ink-secondary">{model.notes}</p>
                  <div className="text-xs text-ink-muted tabular-nums">
                    Weights: ~{model.fp16WeightsGb} GB FP16 · ~{model.qlora4BitGb} GB 4-bit QLoRA ·
                    Template: {model.chatTemplate}
                  </div>
                </div>

                <button
                  type="button"
                  onClick={() => onSelectBaseModel(model.id)}
                  className={`min-h-[44px] inline-flex items-center justify-center gap-1.5 px-4 py-2 rounded-lg text-sm font-medium whitespace-nowrap shrink-0 cursor-pointer transition-colors ${
                    selected
                      ? 'bg-accent text-white'
                      : 'bg-surface border border-border-hairline text-ink hover:bg-surface-subtle'
                  }`}
                >
                  {selected && <Check className="w-4 h-4" />}
                  {selected ? 'Selected' : 'Select model'}
                </button>
              </div>
            );
          })}
        </div>
      </section>

      {/* Protected Adapter Vault */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-surface border border-border-hairline rounded-xl p-5 sm:p-6 space-y-4">
          <div className="flex items-start justify-between gap-3">
            <div className="space-y-1">
              <div className="flex items-center gap-1.5 text-xs font-medium text-ok">
                <Lock className="w-3.5 h-3.5" />
                Permanently locked read-only artifact
              </div>
              <h2 className="text-lg font-semibold text-ink">Existing Sardhan LoRA adapter</h2>
            </div>
          </div>

          <div className="space-y-3">
            <div>
              <label htmlFor="prot-name" className="block text-xs font-medium text-ink mb-1">
                Artifact identifier (locked)
              </label>
              <input
                id="prot-name"
                type="text"
                readOnly
                value={PROTECTED_ADAPTER_ID}
                className="w-full min-h-[44px] rounded-lg border border-border-hairline bg-surface-subtle px-3 text-sm font-mono text-ink cursor-not-allowed"
              />
            </div>

            <div>
              <label htmlFor="prot-path" className="block text-xs font-medium text-ink mb-1">
                Protected local path or Hugging Face repo ID
              </label>
              <input
                id="prot-path"
                type="text"
                value={state.protectedAdapter.pathOrRepo}
                onChange={(e) => onUpdateProtectedAdapter({ pathOrRepo: e.target.value })}
                className="w-full min-h-[44px] rounded-lg border border-border-hairline bg-canvas/50 px-3 text-sm font-mono text-ink"
              />
            </div>

            <div>
              <label htmlFor="prot-notes" className="block text-xs font-medium text-ink mb-1">
                Notes
              </label>
              <textarea
                id="prot-notes"
                rows={3}
                value={state.protectedAdapter.notes}
                onChange={(e) => onUpdateProtectedAdapter({ notes: e.target.value })}
                className="w-full rounded-lg border border-border-hairline bg-canvas/50 p-3 text-sm text-ink"
              />
            </div>

            <p className="text-xs text-ink-muted">
              <code className="font-mono">scripts/train_lora.py</code>, checkpoint recovery, and{' '}
              <code className="font-mono">scripts/export_and_publish.py</code> permanently reject
              any path, symlink target, or repo ID overlapping <code className="font-mono">{PROTECTED_ADAPTER_ID}</code>.
            </p>
          </div>
        </div>

        <div className="bg-surface border border-border-hairline rounded-xl p-5 sm:p-6 space-y-4">
          <div className="space-y-1">
            <div className="text-xs font-medium text-ink-muted">Separate output artifact</div>
            <h2 className="text-lg font-semibold text-ink">Next candidate LoRA run</h2>
          </div>

          <div className="space-y-3">
            <div>
              <label htmlFor="cand-name" className="block text-xs font-medium text-ink mb-1">
                New adapter name
              </label>
              <input
                id="cand-name"
                type="text"
                value={state.loraConfig.candidateAdapterName}
                onChange={(e) => onUpdateCandidateName(e.target.value)}
                className="w-full min-h-[44px] rounded-lg border border-border-hairline bg-surface px-3 text-sm font-mono text-ink"
              />
            </div>

            <div className="text-xs text-ink-secondary space-y-1 pt-1">
              <div>
                Output directory:{' '}
                <code className="font-mono text-ink bg-surface-subtle px-1.5 py-0.5 rounded">
                  {state.loraConfig.outputDir}
                </code>
              </div>
              <div>
                Checkpoints:{' '}
                <code className="font-mono text-ink bg-surface-subtle px-1.5 py-0.5 rounded">
                  {state.loraConfig.outputDir}/checkpoint-*
                </code>
              </div>
              <div>
                Final adapter & tokenizer:{' '}
                <code className="font-mono text-ink bg-surface-subtle px-1.5 py-0.5 rounded">
                  {state.loraConfig.outputDir}/final_adapter
                </code>
              </div>
            </div>

            {nameConflict ? (
              <div className="rounded-lg bg-danger-soft border border-red-200 p-3 text-xs text-danger flex items-start gap-2">
                <ShieldAlert className="w-4 h-4 shrink-0 mt-0.5" />
                <div>
                  Safety conflict: the candidate adapter name or output directory overlaps protected
                  artifact <code className="font-mono">{PROTECTED_ADAPTER_ID}</code>. Choose a
                  distinct name such as <code className="font-mono">sardhan-lora-v1</code>.
                </div>
              </div>
            ) : (
              <div className="rounded-lg bg-ok-soft border border-emerald-200 p-3 text-xs text-ok">
                Artifact paths are cleanly separated. Existing {PROTECTED_ADAPTER_ID} remains untouched.
              </div>
            )}
          </div>
        </div>
      </section>
    </div>
  );
}
