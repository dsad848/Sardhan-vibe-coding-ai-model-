/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import { useEffect, useMemo, useState } from 'react';
import {
  LayoutDashboard,
  Stethoscope,
  Layers,
  Database,
  Cpu,
  SlidersHorizontal,
  BarChart3,
  MessageSquareCode,
  FolderGit2,
  Download,
  Menu,
  X,
  RotateCcw,
} from 'lucide-react';
import { createInitialFactoryState } from './data/defaults';
import {
  computeSha256Hex,
  getPreparedTrainJsonl,
  processRawDataset,
} from './lib/datasetEngine';
import { downloadRepoZip, generateRepoFiles } from './lib/projectGenerator';
import {
  ComputeChecklist,
  DatasetPipelineOptions,
  DiagnosticCheckItem,
  FactoryState,
  ImportedEvalReport,
  ImportedTrainingRun,
  LoraConfig,
  PROTECTED_ADAPTER_ID,
  PublishApproval,
  TabId,
  UnifiedDiagnosticReport,
  VerifiedComputeReport,
} from './types/factory';
import { OverviewView } from './components/OverviewView';
import { DiagnosticView } from './components/DiagnosticView';
import { ModelsView } from './components/ModelsView';
import { DatasetView } from './components/DatasetView';
import { ComputeView } from './components/ComputeView';
import { TrainView } from './components/TrainView';
import { EvaluateView } from './components/EvaluateView';
import { ChatView } from './components/ChatView';
import { FilesView } from './components/FilesView';

const STORAGE_KEY = 'sardhan_ai_factory_state_v1';

interface NavItem {
  id: TabId;
  label: string;
  shortLabel: string;
  icon: typeof LayoutDashboard;
  group: 'start' | 'pipeline' | 'tools';
}

const NAV_ITEMS: NavItem[] = [
  { id: 'overview', label: 'Overview', shortLabel: 'Home', icon: LayoutDashboard, group: 'start' },
  { id: 'diagnose', label: '01. Diagnostic', shortLabel: 'Diagnose', icon: Stethoscope, group: 'pipeline' },
  { id: 'models', label: '02. Models & Lock', shortLabel: 'Models', icon: Layers, group: 'pipeline' },
  { id: 'dataset', label: '03. Dataset Lab', shortLabel: 'Dataset', icon: Database, group: 'pipeline' },
  { id: 'compute', label: '04. Free Compute', shortLabel: 'Compute', icon: Cpu, group: 'pipeline' },
  { id: 'train', label: '05. LoRA & Logs', shortLabel: 'Train', icon: SlidersHorizontal, group: 'pipeline' },
  { id: 'evaluate', label: '06. Eval & Export', shortLabel: 'Evaluate', icon: BarChart3, group: 'pipeline' },
  { id: 'chat', label: 'Chat Test', shortLabel: 'Chat', icon: MessageSquareCode, group: 'tools' },
  { id: 'files', label: 'Project Files', shortLabel: 'Files', icon: FolderGit2, group: 'tools' },
];

function loadInitialState(): FactoryState {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return createInitialFactoryState();
    const parsed = JSON.parse(raw) as Partial<FactoryState>;
    const base = createInitialFactoryState();
    return {
      ...base,
      ...parsed,
      protectedAdapter: {
        ...base.protectedAdapter,
        ...(parsed.protectedAdapter ?? {}),
        // Permanently lock the protected adapter identity and read-only flag
        name: PROTECTED_ADAPTER_ID,
        locked: true,
      },
      datasetOptions: { ...base.datasetOptions, ...(parsed.datasetOptions ?? {}) },
      loraConfig: { ...base.loraConfig, ...(parsed.loraConfig ?? {}) },
      publishApproval: { ...base.publishApproval, ...(parsed.publishApproval ?? {}) },
      computeChecklists: { ...base.computeChecklists, ...(parsed.computeChecklists ?? {}) },
      importedDiagnosticReport: parsed.importedDiagnosticReport ?? null,
      verifiedComputeReport: parsed.verifiedComputeReport ?? null,
      importedEvalReports: {
        ...base.importedEvalReports,
        ...(parsed.importedEvalReports ?? {}),
      },
      diagnosticChecks: Array.isArray(parsed.diagnosticChecks)
        ? parsed.diagnosticChecks
        : base.diagnosticChecks,
    };
  } catch {
    return createInitialFactoryState();
  }
}

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>('overview');
  const [state, setState] = useState<FactoryState>(loadInitialState);
  const [rawDatasetText, setRawDatasetText] = useState('');
  const [datasetSourceName, setDatasetSourceName] = useState('');
  const [isSampleFixture, setIsSampleFixture] = useState(false);
  const [datasetFingerprint, setDatasetFingerprint] = useState<string>('');
  const [exporting, setExporting] = useState(false);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [notice, setNotice] = useState<{ tone: 'ok' | 'error'; text: string } | null>(null);

  useEffect(() => {
    try {
      localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({ ...state, savedAt: new Date().toISOString() })
      );
    } catch {
      // Ignore storage quota errors on mobile private tabs
    }
  }, [state]);

  const basePreparedDataset = useMemo(() => {
    if (!rawDatasetText.trim()) return null;
    return processRawDataset(rawDatasetText, 'auto', state.datasetOptions, isSampleFixture);
  }, [rawDatasetText, state.datasetOptions, isSampleFixture]);

  useEffect(() => {
    let cancelled = false;
    if (!basePreparedDataset || basePreparedDataset.trainRows.length === 0) {
      setDatasetFingerprint('');
      return;
    }
    const trainJsonl = getPreparedTrainJsonl(basePreparedDataset, state.datasetOptions.systemPrompt);
    computeSha256Hex(trainJsonl)
      .then((hex) => {
        if (!cancelled) setDatasetFingerprint(hex);
      })
      .catch(() => {
        if (!cancelled) setDatasetFingerprint('');
      });
    return () => {
      cancelled = true;
    };
  }, [basePreparedDataset, state.datasetOptions.systemPrompt]);

  const preparedDataset = useMemo(() => {
    if (!basePreparedDataset) return null;
    return {
      ...basePreparedDataset,
      datasetFingerprint: datasetFingerprint || undefined,
      datasetVersion: state.loraConfig.datasetVersion,
    };
  }, [basePreparedDataset, datasetFingerprint, state.loraConfig.datasetVersion]);

  const repoFileCount = useMemo(
    () => generateRepoFiles(state, preparedDataset).length,
    [state, preparedDataset]
  );

  const showNotice = (tone: 'ok' | 'error', text: string) => {
    setNotice({ tone, text });
    setTimeout(() => {
      setNotice((prev) => (prev?.text === text ? null : prev));
    }, 4000);
  };

  const handleNavigate = (tab: TabId) => {
    setActiveTab(tab);
    setMobileMenuOpen(false);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const handleExportZip = async () => {
    setExporting(true);
    try {
      const count = await downloadRepoZip(state, preparedDataset);
      showNotice('ok', `Exported sardhan-ai-factory.zip with ${count} repository files.`);
    } catch (err) {
      showNotice('error', `Export failed: ${(err as Error).message}`);
    } finally {
      setExporting(false);
    }
  };

  const handleUpdateCheck = (
    id: DiagnosticCheckItem['id'],
    patch: Partial<DiagnosticCheckItem>
  ) => {
    setState((prev) => ({
      ...prev,
      diagnosticChecks: prev.diagnosticChecks.map((item) =>
        item.id === id ? { ...item, ...patch } : item
      ),
    }));
  };

  const handleImportDiagnosticReport = (report: UnifiedDiagnosticReport | null) => {
    setState((prev) => {
      if (!report) {
        return { ...prev, importedDiagnosticReport: null };
      }
      // Sync the 6 check statuses & evidence directly from the verified Python report
      const syncedChecks = prev.diagnosticChecks.map((item) => {
        const match = report.checks.find((c) => c.id === item.id);
        if (!match) return item;
        return {
          ...item,
          status: match.status,
          findings: match.evidence,
        };
      });
      return {
        ...prev,
        importedDiagnosticReport: report,
        diagnosticChecks: syncedChecks,
      };
    });
    if (report) {
      showNotice(
        report.overall_status === 'PASS' ? 'ok' : 'error',
        `Imported diagnostic_report.json (v${report.schema_version}): overall_status=${report.overall_status}.`
      );
    }
  };

  const handleImportComputeReport = (report: VerifiedComputeReport | null) => {
    setState((prev) => ({ ...prev, verifiedComputeReport: report }));
    if (report) {
      showNotice(
        report.training_compatible ? 'ok' : 'error',
        report.training_compatible
          ? `Verified CUDA GPU report imported: ${report.gpu_name ?? 'CUDA'}.`
          : 'Compute report imported: no compatible CUDA GPU detected on that host.'
      );
    }
  };

  const handleUpdateDatasetOptions = (patch: Partial<DatasetPipelineOptions>) => {
    setState((prev) => ({
      ...prev,
      datasetOptions: { ...prev.datasetOptions, ...patch },
    }));
  };

  const handleUpdateChecklist = (providerId: string, patch: Partial<ComputeChecklist>) => {
    setState((prev) => {
      const next: Record<string, ComputeChecklist> = { ...prev.computeChecklists };
      if (patch.selectedForTraining) {
        Object.keys(next).forEach((k) => {
          next[k] = { ...next[k], selectedForTraining: false };
        });
      }
      next[providerId] = { ...next[providerId], ...patch };
      return { ...prev, computeChecklists: next };
    });
  };

  const handleUpdateLoraConfig = (patch: Partial<LoraConfig>) => {
    setState((prev) => ({
      ...prev,
      loraConfig: { ...prev.loraConfig, ...patch },
    }));
  };

  const handleUpdateCandidateName = (name: string) => {
    const clean = name.replace(/\s+/g, '-');
    setState((prev) => ({
      ...prev,
      candidateAdapterName: clean,
      loraConfig: {
        ...prev.loraConfig,
        candidateAdapterName: clean,
        outputDir: `artifacts/${clean || 'sardhan-lora-v1'}`,
      },
    }));
  };

  const handleImportEval = (
    role: 'base' | 'existing_adapter' | 'candidate_adapter',
    report: ImportedEvalReport | null
  ) => {
    setState((prev) => ({
      ...prev,
      importedEvalReports: { ...prev.importedEvalReports, [role]: report },
    }));
  };

  const handleImportTrainingRun = (run: ImportedTrainingRun | null) => {
    setState((prev) => ({ ...prev, importedTrainingRun: run }));
  };

  const handleUpdatePublish = (patch: Partial<PublishApproval>) => {
    setState((prev) => ({
      ...prev,
      publishApproval: { ...prev.publishApproval, ...patch },
    }));
  };

  const handleReset = () => {
    setState(createInitialFactoryState());
    setRawDatasetText('');
    setDatasetSourceName('');
    setIsSampleFixture(false);
    setDatasetFingerprint('');
    localStorage.removeItem(STORAGE_KEY);
    setMobileMenuOpen(false);
    setActiveTab('overview');
    showNotice('ok', 'Workbench reset to clean defaults.');
  };

  const currentNav = NAV_ITEMS.find((i) => i.id === activeTab) ?? NAV_ITEMS[0];
  const mobilePrimaryTabs: TabId[] = ['overview', 'diagnose', 'dataset', 'train'];

  return (
    <div className="min-h-screen bg-canvas text-ink flex flex-col lg:flex-row">
      {/* Desktop Sidebar */}
      <aside className="hidden lg:flex lg:flex-col lg:w-[248px] lg:shrink-0 bg-surface border-r border-border-hairline sticky top-0 h-screen">
        <div className="h-14 px-5 flex items-center border-b border-border-hairline">
          <button
            type="button"
            onClick={() => handleNavigate('overview')}
            className="font-display text-base font-bold tracking-tight text-ink whitespace-nowrap cursor-pointer"
          >
            Sardhan AI Factory
          </button>
        </div>

        <nav className="flex-1 overflow-y-auto px-3 py-4 space-y-5" aria-label="Workbench navigation">
          {(
            [
              ['start', 'Workspace'],
              ['pipeline', 'Fine-Tuning Pipeline'],
              ['tools', 'Testing & Deliverables'],
            ] as const
          ).map(([group, heading]) => (
            <div key={group} className="space-y-1">
              <div className="px-2.5 pb-1 text-[11px] font-medium text-ink-muted">{heading}</div>
              {NAV_ITEMS.filter((i) => i.group === group).map((item) => {
                const Icon = item.icon;
                const active = activeTab === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => handleNavigate(item.id)}
                    className={`w-full min-h-[40px] flex items-center gap-2.5 px-2.5 py-2 rounded-lg text-sm transition-colors whitespace-nowrap cursor-pointer ${
                      active
                        ? 'bg-accent-soft text-accent font-medium'
                        : 'text-ink-secondary hover:bg-canvas hover:text-ink'
                    }`}
                  >
                    <Icon className="w-4 h-4 shrink-0" />
                    <span className="truncate">{item.label}</span>
                  </button>
                );
              })}
            </div>
          ))}
        </nav>

        <div className="p-3 border-t border-border-hairline space-y-2">
          <button
            type="button"
            onClick={handleReset}
            className="w-full min-h-[38px] flex items-center justify-center gap-2 px-3 py-1.5 rounded-lg text-xs text-ink-muted hover:text-danger hover:bg-danger-soft transition-colors cursor-pointer"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            Reset local workspace
          </button>
        </div>
      </aside>

      {/* Main Column */}
      <div className="flex-1 min-w-0 flex flex-col">
        {/* Top Bar (Desktop 56px, Mobile 52px) */}
        <header className="sticky top-0 z-30 h-[52px] lg:h-14 bg-surface/95 backdrop-blur-sm border-b border-border-hairline px-4 lg:px-8 flex items-center justify-between gap-4">
          <div className="flex items-center gap-2 min-w-0">
            <span className="lg:hidden font-display text-[15px] font-bold tracking-tight text-ink whitespace-nowrap shrink-0">
              Sardhan AI
            </span>
            <span className="hidden lg:inline text-sm text-ink-muted whitespace-nowrap">
              Sardhan AI Factory
            </span>
            <span className="text-border-hairline" aria-hidden="true">
              /
            </span>
            <span className="text-sm font-medium text-ink truncate">{currentNav.label}</span>
          </div>

          <button
            type="button"
            onClick={handleExportZip}
            disabled={exporting}
            className="min-h-[38px] inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg bg-accent text-white text-xs font-medium hover:bg-accent-hover transition-colors whitespace-nowrap shrink-0 cursor-pointer disabled:opacity-60"
          >
            <Download className="w-3.5 h-3.5" />
            <span className="hidden sm:inline">{exporting ? 'Packing...' : 'Export Project (.zip)'}</span>
            <span className="sm:hidden">{exporting ? '...' : 'Export'}</span>
          </button>
        </header>

        {/* Inline Notice */}
        {notice && (
          <div
            role="status"
            className={`mx-4 lg:mx-8 mt-4 px-4 py-2.5 rounded-lg border text-xs font-medium flex items-center justify-between gap-3 ${
              notice.tone === 'ok'
                ? 'bg-ok-soft border-emerald-200 text-ok'
                : 'bg-danger-soft border-red-200 text-danger'
            }`}
          >
            <span>{notice.text}</span>
            <button
              type="button"
              onClick={() => setNotice(null)}
              aria-label="Dismiss notification"
              className="cursor-pointer"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        )}

        {/* Viewport Content */}
        <main className="flex-1 w-full max-w-[1160px] mx-auto px-4 py-6 lg:px-8 lg:py-8 pb-24 lg:pb-12">
          {activeTab === 'overview' && (
            <OverviewView
              state={state}
              preparedDataset={preparedDataset}
              repoFileCount={repoFileCount}
              onNavigate={handleNavigate}
              onExportZip={handleExportZip}
              exporting={exporting}
            />
          )}
          {activeTab === 'diagnose' && (
            <DiagnosticView
              state={state}
              datasetFingerprint={datasetFingerprint || undefined}
              onUpdateCheck={handleUpdateCheck}
              onImportDiagnosticReport={handleImportDiagnosticReport}
              onUpdateSamplePrompt={(val) =>
                setState((prev) => ({ ...prev, diagnosticSamplePrompt: val }))
              }
              onUpdateSampleOutput={(val) =>
                setState((prev) => ({ ...prev, diagnosticSampleOutput: val }))
              }
              onOpenTrain={() => handleNavigate('train')}
            />
          )}
          {activeTab === 'models' && (
            <ModelsView
              state={state}
              onSelectBaseModel={(modelId) =>
                setState((prev) => ({ ...prev, baseModelId: modelId }))
              }
              onUpdateProtectedAdapter={(patch) =>
                setState((prev) => ({
                  ...prev,
                  protectedAdapter: {
                    ...prev.protectedAdapter,
                    ...patch,
                    // Never allow unlocking or renaming protected adapter
                    name: PROTECTED_ADAPTER_ID,
                    locked: true,
                  },
                }))
              }
              onUpdateCandidateName={handleUpdateCandidateName}
            />
          )}
          {activeTab === 'dataset' && (
            <DatasetView
              rawDatasetText={rawDatasetText}
              datasetSourceName={datasetSourceName}
              isSampleFixture={isSampleFixture}
              options={state.datasetOptions}
              result={preparedDataset}
              onChangeRaw={(text, name, isSample) => {
                setRawDatasetText(text);
                setDatasetSourceName(name);
                setIsSampleFixture(isSample);
              }}
              onUpdateOptions={handleUpdateDatasetOptions}
              onClear={() => {
                setRawDatasetText('');
                setDatasetSourceName('');
                setIsSampleFixture(false);
                setDatasetFingerprint('');
              }}
            />
          )}
          {activeTab === 'compute' && (
            <ComputeView
              state={state}
              onUpdateChecklist={handleUpdateChecklist}
              onImportComputeReport={handleImportComputeReport}
            />
          )}
          {activeTab === 'train' && (
            <TrainView
              state={state}
              datasetFingerprint={datasetFingerprint || undefined}
              onUpdateLoraConfig={handleUpdateLoraConfig}
              onImportTrainingRun={handleImportTrainingRun}
              onNavigateDiagnose={() => handleNavigate('diagnose')}
            />
          )}
          {activeTab === 'evaluate' && (
            <EvaluateView
              state={state}
              onImportEval={handleImportEval}
              onUpdatePublish={handleUpdatePublish}
            />
          )}
          {activeTab === 'chat' && (
            <ChatView
              state={state}
              onUpdateEndpoint={(url) =>
                setState((prev) => ({ ...prev, realEndpointUrl: url }))
              }
            />
          )}
          {activeTab === 'files' && (
            <FilesView
              state={state}
              preparedDataset={preparedDataset}
              onExportZip={handleExportZip}
              exporting={exporting}
            />
          )}
        </main>
      </div>

      {/* Android / Mobile Bottom Navigation Bar */}
      <nav
        aria-label="Mobile navigation"
        className="lg:hidden fixed bottom-0 left-0 right-0 z-40 bg-surface/95 backdrop-blur-md border-t border-border-hairline grid grid-cols-5 h-14 pb-safe"
      >
        {mobilePrimaryTabs.map((tabId) => {
          const item = NAV_ITEMS.find((i) => i.id === tabId)!;
          const Icon = item.icon;
          const active = activeTab === tabId;
          return (
            <button
              key={tabId}
              type="button"
              onClick={() => handleNavigate(tabId)}
              className={`min-h-[44px] flex flex-col items-center justify-center gap-0.5 cursor-pointer ${
                active ? 'text-accent' : 'text-ink-muted'
              }`}
            >
              <Icon className="w-5 h-5" />
              <span className="text-[10px] font-medium leading-none">{item.shortLabel}</span>
            </button>
          );
        })}

        <button
          type="button"
          onClick={() => setMobileMenuOpen(true)}
          className={`min-h-[44px] flex flex-col items-center justify-center gap-0.5 cursor-pointer ${
            !mobilePrimaryTabs.includes(activeTab) ? 'text-accent' : 'text-ink-muted'
          }`}
        >
          <Menu className="w-5 h-5" />
          <span className="text-[10px] font-medium leading-none">More</span>
        </button>
      </nav>

      {/* Mobile Slide-Up More Sheet */}
      {mobileMenuOpen && (
        <div
          className="lg:hidden fixed inset-0 z-50 bg-black/40 backdrop-blur-[1px] flex items-end"
          onClick={() => setMobileMenuOpen(false)}
        >
          <div
            className="w-full bg-surface rounded-t-2xl border-t border-border-hairline p-4 pb-6 space-y-2"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="w-10 h-1 rounded-full bg-border-hairline mx-auto mb-3" />
            <div className="flex items-center justify-between px-2 pb-1">
              <span className="text-sm font-semibold text-ink">All stages & tools</span>
              <button
                type="button"
                onClick={() => setMobileMenuOpen(false)}
                aria-label="Close menu"
                className="min-h-[40px] min-w-[40px] flex items-center justify-center rounded-lg text-ink-muted"
              >
                <X className="w-5 h-5" />
              </button>
            </div>
            <div className="divide-y divide-border-hairline">
              {NAV_ITEMS.filter((i) => !mobilePrimaryTabs.includes(i.id)).map((item) => {
                const Icon = item.icon;
                const active = activeTab === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => handleNavigate(item.id)}
                    className={`w-full min-h-[48px] px-2 flex items-center gap-3 text-sm cursor-pointer ${
                      active ? 'text-accent font-medium' : 'text-ink'
                    }`}
                  >
                    <Icon className="w-4 h-4 shrink-0" />
                    <span>{item.label}</span>
                  </button>
                );
              })}
            </div>
            <div className="pt-2 border-t border-border-hairline">
              <button
                type="button"
                onClick={handleReset}
                className="w-full min-h-[44px] flex items-center justify-center gap-2 rounded-lg text-xs text-danger hover:bg-danger-soft cursor-pointer"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                Reset local workspace
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
