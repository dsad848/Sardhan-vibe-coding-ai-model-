import { useState } from 'react';
import { ExternalLink, RefreshCw, Check } from 'lucide-react';
import { COMPUTE_PROVIDERS } from '../data/defaults';
import { ComputeChecklist, FactoryState } from '../types/factory';

interface ComputeViewProps {
  state: FactoryState;
  onUpdateChecklist: (providerId: string, patch: Partial<ComputeChecklist>) => void;
}

interface DeviceProbe {
  cpuCores: number | string;
  deviceMemoryGb: number | string;
  webGpuAvailable: string;
  platformHint: string;
  checkedAt: string;
}

export function ComputeView({ state, onUpdateChecklist }: ComputeViewProps) {
  const [probe, setProbe] = useState<DeviceProbe | null>(null);
  const [probing, setProbing] = useState(false);

  const runBrowserProbe = async () => {
    setProbing(true);
    const nav = navigator as Navigator & {
      deviceMemory?: number;
      gpu?: { requestAdapter?: () => Promise<unknown> };
    };
    let webGpu = 'Not supported in this browser';
    if (nav.gpu && typeof nav.gpu.requestAdapter === 'function') {
      try {
        const adapter = await nav.gpu.requestAdapter();
        webGpu = adapter
          ? 'WebGPU adapter exposed (for browser inference only, not PyTorch LoRA)'
          : 'WebGPU API present, no adapter returned';
      } catch {
        webGpu = 'WebGPU check declined or unavailable';
      }
    }
    const isAndroid = /android/i.test(navigator.userAgent);
    setProbe({
      cpuCores: navigator.hardwareConcurrency || 'Unavailable',
      deviceMemoryGb: nav.deviceMemory ? `~${nav.deviceMemory} GB (browser cap)` : 'Unavailable',
      webGpuAvailable: webGpu,
      platformHint: isAndroid ? 'Android device browser detected' : 'Desktop / other browser',
      checkedAt: new Date().toLocaleTimeString(),
    });
    setProbing(false);
  };

  const selectedProvider = COMPUTE_PROVIDERS.find(
    (p) => state.computeChecklists[p.id]?.selectedForTraining
  );

  return (
    <div className="space-y-8">
      <header className="flex flex-col gap-4 md:flex-row md:items-end md:justify-between border-b border-border-hairline pb-6">
        <div className="space-y-2 max-w-2xl">
          <p className="text-xs font-medium text-ink-muted">
            Stage 04 · No Google Colab · No paid GPUs or billing cards
          </p>
          <h1 className="text-2xl sm:text-3xl font-semibold tracking-tight text-ink">
            Free Compute Discovery & Eligibility
          </h1>
          <p className="text-sm leading-relaxed text-ink-secondary">
            Review legitimate free compute tiers honestly before executing any job. No server-side
            GPU availability is claimed or invented here — confirm quotas directly in your own
            account before running scripts.
          </p>
        </div>

        <button
          type="button"
          onClick={runBrowserProbe}
          disabled={probing}
          className="min-h-[44px] inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-surface border border-border-hairline text-sm font-medium text-ink hover:bg-surface-subtle transition-colors whitespace-nowrap shrink-0 cursor-pointer disabled:opacity-60"
        >
          <RefreshCw className={`w-4 h-4 ${probing ? 'animate-spin' : ''}`} />
          Probe this browser device
        </button>
      </header>

      {/* Honest Device Probe */}
      {probe && (
        <section className="bg-surface border border-border-hairline rounded-xl p-5 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          <div>
            <div className="text-xs text-ink-muted">Browser class</div>
            <div className="mt-1 text-sm font-semibold text-ink">{probe.platformHint}</div>
          </div>
          <div>
            <div className="text-xs text-ink-muted">Logical CPU cores</div>
            <div className="mt-1 text-sm font-semibold text-ink tabular-nums">
              {probe.cpuCores}
            </div>
          </div>
          <div>
            <div className="text-xs text-ink-muted">Reported memory</div>
            <div className="mt-1 text-sm font-semibold text-ink tabular-nums">
              {probe.deviceMemoryGb}
            </div>
          </div>
          <div>
            <div className="text-xs text-ink-muted">WebGPU probe ({probe.checkedAt})</div>
            <div className="mt-1 text-xs font-medium text-ink-secondary">
              {probe.webGpuAvailable}
            </div>
          </div>
        </section>
      )}

      {/* Honest Current Status Banner */}
      <section className="bg-surface border border-border-hairline rounded-xl p-5 space-y-1.5">
        <div className="text-xs text-ink-muted">Current training target status</div>
        {selectedProvider ? (
          <div className="text-sm text-ink">
            <span className="font-semibold text-warn">Manually selected:</span>{' '}
            {selectedProvider.name}. Remember to verify live free GPU quota right before executing{' '}
            <code className="font-mono text-xs bg-surface-subtle px-1 py-0.5 rounded">
              python scripts/train_lora.py
            </code>
            .
          </div>
        ) : (
          <div className="text-sm text-ink-secondary">
            No free GPU compute verified yet. This workbench prepares your complete dataset,
            configuration, and training ZIP package honestly without claiming training ran.
          </div>
        )}
      </section>

      {/* Provider Comparison Matrix */}
      <section className="space-y-4">
        <h2 className="text-lg font-semibold text-ink">Legitimate free-tier comparison</h2>

        <div className="bg-surface border border-border-hairline rounded-xl overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-canvas text-ink-muted border-b border-border-hairline">
                <tr>
                  <th className="py-3 px-4 font-medium">Provider</th>
                  <th className="py-3 px-4 font-medium">Hardware</th>
                  <th className="py-3 px-4 font-medium">Free quota & limit</th>
                  <th className="py-3 px-4 font-medium">LoRA training</th>
                  <th className="py-3 px-4 font-medium">Gradio demo</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-border-hairline">
                {COMPUTE_PROVIDERS.map((p) => (
                  <tr key={p.id} className="hover:bg-canvas/50 align-top">
                    <td className="py-3.5 px-4 font-medium text-ink whitespace-nowrap">
                      <a
                        href={p.verifiedUrl}
                        target="_blank"
                        rel="noreferrer"
                        className="inline-flex items-center gap-1 hover:text-accent hover:underline"
                      >
                        {p.name}
                        <ExternalLink className="w-3 h-3" />
                      </a>
                    </td>
                    <td className="py-3.5 px-4 text-ink-secondary">{p.gpuSpec}</td>
                    <td className="py-3.5 px-4 text-ink-secondary">
                      <div>{p.quotaSpec}</div>
                      <div className="text-ink-muted">{p.sessionLimit}</div>
                    </td>
                    <td className="py-3.5 px-4 font-medium whitespace-nowrap">
                      {p.trainingSuitable === 'yes' && <span className="text-ok">Suitable</span>}
                      {p.trainingSuitable === 'limited' && (
                        <span className="text-warn">Limited quota</span>
                      )}
                      {p.trainingSuitable === 'no' && <span className="text-danger">Not suitable</span>}
                    </td>
                    <td className="py-3.5 px-4 font-medium whitespace-nowrap">
                      {p.inferenceSuitable === 'yes' && <span className="text-ok">Suitable</span>}
                      {p.inferenceSuitable === 'limited' && (
                        <span className="text-warn">Slow / CPU</span>
                      )}
                      {p.inferenceSuitable === 'no' && <span className="text-danger">No</span>}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      {/* Per-provider Eligibility Checklists */}
      <section className="space-y-4">
        <h2 className="text-lg font-semibold text-ink">Account & zero-cost eligibility checks</h2>
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          {COMPUTE_PROVIDERS.map((p) => {
            const chk = state.computeChecklists[p.id];
            const ready =
              chk.accountCreated &&
              chk.phoneOrIdVerified &&
              chk.noBillingCardAttached &&
              chk.quotaChecked;
            return (
              <div
                key={p.id}
                className="bg-surface border border-border-hairline rounded-xl p-5 space-y-3"
              >
                <div className="flex items-start justify-between gap-3">
                  <div className="space-y-0.5">
                    <div className="text-xs text-ink-muted">
                      {ready ? 'Checklist complete' : 'Manual verification required'}
                    </div>
                    <h3 className="text-base font-semibold text-ink">{p.name}</h3>
                  </div>
                  {p.trainingSuitable !== 'no' && (
                    <button
                      type="button"
                      onClick={() =>
                        onUpdateChecklist(p.id, {
                          selectedForTraining: !chk.selectedForTraining,
                        })
                      }
                      className={`min-h-[38px] inline-flex items-center gap-1 px-3 py-1.5 rounded-lg text-xs font-medium whitespace-nowrap shrink-0 cursor-pointer transition-colors ${
                        chk.selectedForTraining
                          ? 'bg-accent text-white'
                          : 'bg-surface border border-border-hairline text-ink hover:bg-surface-subtle'
                      }`}
                    >
                      {chk.selectedForTraining && <Check className="w-3.5 h-3.5" />}
                      {chk.selectedForTraining ? 'Selected' : 'Use for package'}
                    </button>
                  )}
                </div>

                <p className="text-xs text-ink-secondary">{p.caveats}</p>
                <p className="text-xs text-ink-muted">
                  <span className="font-medium text-ink">Android usability:</span>{' '}
                  {p.androidBrowserUsable}
                </p>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5 pt-2 border-t border-border-hairline text-xs">
                  {(
                    [
                      ['accountCreated', 'Free account exists'],
                      ['phoneOrIdVerified', 'Phone / verification done'],
                      ['noBillingCardAttached', 'No paid card attached'],
                      ['quotaChecked', 'Live free quota checked'],
                    ] as const
                  ).map(([field, label]) => (
                    <label
                      key={field}
                      className="flex items-center gap-2 min-h-[34px] cursor-pointer text-ink-secondary"
                    >
                      <input
                        type="checkbox"
                        checked={chk[field]}
                        onChange={(e) =>
                          onUpdateChecklist(p.id, { [field]: e.target.checked })
                        }
                        className="w-4 h-4 accent-accent rounded"
                      />
                      {label}
                    </label>
                  ))}
                </div>
              </div>
            );
          })}
        </div>
      </section>
    </div>
  );
}
