export type TabId =
  | 'overview'
  | 'diagnose'
  | 'models'
  | 'dataset'
  | 'compute'
  | 'train'
  | 'evaluate'
  | 'chat'
  | 'files';

export type CheckStatus = 'pending' | 'pass' | 'issue' | 'fail';

export const DIAGNOSTIC_SCHEMA_VERSION = '1.0.0' as const;
export const BENCHMARK_VERSION = 'eval-tasks-v1.0.0' as const;
export const PROTECTED_ADAPTER_ID = 'sardhan-lora-v0' as const;
export const DEFAULT_BASE_MODEL_ID = 'Qwen/Qwen2.5-Coder-0.5B-Instruct' as const;

export const REQUIRED_DIAGNOSTIC_CHECK_IDS = [
  'dataset_format',
  'prompt_construction',
  'code_extraction',
  'syntax_runtime',
  'unit_test_harness',
  'model_adapter_loading',
] as const;

export type DiagnosticCheckId = (typeof REQUIRED_DIAGNOSTIC_CHECK_IDS)[number];

export interface BaseModelOption {
  id: string;
  label: string;
  paramsB: number;
  license: string;
  licenseOk: boolean;
  contextLength: number;
  chatTemplate: 'chatml' | 'deepseek' | 'starcoder';
  fp16WeightsGb: number;
  qlora4BitGb: number;
  notes: string;
  recommended: boolean;
}

export interface ProtectedArtifact {
  name: string;
  pathOrRepo: string;
  locked: boolean;
  notes: string;
}

export interface DiagnosticCheckItem {
  id: DiagnosticCheckId;
  title: string;
  summary: string;
  status: CheckStatus;
  findings: string;
  rootCauseHint: string;
  remediation: string;
}

export interface CanonicalHarnessTaskResult {
  task_id: string;
  passed: boolean;
  error_type: string;
  message: string;
}

export interface CanonicalHarnessSummary {
  total: number;
  passed: number;
  failed: number;
  all_canonical_passed: boolean;
  sandbox_mode: 'docker' | 'restricted_host_canonical_only' | 'unavailable';
  results: CanonicalHarnessTaskResult[];
}

export interface DiagnosticReportCheck {
  id: DiagnosticCheckId;
  title: string;
  status: CheckStatus;
  evidence: string;
  remediation: string;
}

export interface UnifiedDiagnosticReport {
  schema_version: string;
  base_model_id: string;
  dataset_fingerprint: string;
  dataset_version: string;
  protected_adapter_id: string;
  benchmark_version: string;
  generated_at: string;
  overall_status: 'PASS' | 'FAIL';
  canonical_harness: CanonicalHarnessSummary;
  checks: DiagnosticReportCheck[];
}

export interface DiagnosticGateEvaluation {
  unlocked: boolean;
  reasons: string[];
  passedCount: number;
  issueCount: number;
  pendingCount: number;
  failCount: number;
  missingEvidenceCount: number;
  canonicalPassed: boolean;
  schemaValid: boolean;
  identityMatches: boolean;
}

export interface DatasetRow {
  id: string;
  instruction: string;
  input: string;
  output: string;
  sourceSchema: 'alpaca' | 'prompt_completion' | 'chatml' | 'unknown';
  system?: string;
}

export interface FlaggedRow {
  lineNumber: number;
  reason: string;
  preview: string;
}

export interface DatasetPipelineOptions {
  stripEmpty: boolean;
  normalizeLineEndings: boolean;
  deduplicateExact: boolean;
  deduplicateNormalized: boolean;
  removeStubOutputs: boolean;
  requireCodeFenceOrDef: boolean;
  minOutputChars: number;
  maxTotalChars: number;
  systemPrompt: string;
  trainRatio: number;
  seed: number;
}

export interface PreparedDatasetResult {
  rawCount: number;
  cleanedRows: DatasetRow[];
  removedDuplicates: number;
  flaggedRows: FlaggedRow[];
  trainRows: DatasetRow[];
  valRows: DatasetRow[];
  estimatedTrainTokens: number;
  estimatedValTokens: number;
  schemaBreakdown: Record<string, number>;
  isSampleFixture: boolean;
  datasetFingerprint?: string;
  datasetVersion?: string;
}

export interface ComputeProvider {
  id: string;
  name: string;
  category: 'free_gpu' | 'zero_gpu' | 'free_cpu' | 'local';
  gpuSpec: string;
  memorySpec: string;
  quotaSpec: string;
  sessionLimit: string;
  trainingSuitable: 'yes' | 'limited' | 'no';
  inferenceSuitable: 'yes' | 'limited' | 'no';
  androidBrowserUsable: string;
  accountRequirements: string;
  caveats: string;
  verifiedUrl: string;
}

export interface ComputeChecklist {
  providerId: string;
  accountCreated: boolean;
  phoneOrIdVerified: boolean;
  noBillingCardAttached: boolean;
  quotaChecked: boolean;
  selectedForTraining: boolean;
  notes: string;
}

export interface VerifiedComputeReport {
  schema_version: string;
  checked_at: string;
  provider_name: string;
  cuda_available: boolean;
  gpu_name: string | null;
  vram_gb: number | null;
  bf16_supported: boolean;
  free_disk_gb: number | null;
  python_version: string;
  torch_version: string | null;
  training_compatible: boolean;
  notes: string;
}

export interface LoraConfig {
  rank: number;
  alpha: number;
  dropout: number;
  targetModules: string[];
  quantization: 'none_fp16' | 'none_bf16' | '4bit_nf4';
  learningRate: number;
  batchSize: number;
  gradAccumSteps: number;
  epochs: number;
  maxSeqLength: number;
  lrScheduler: 'cosine' | 'linear' | 'constant_with_warmup';
  warmupRatio: number;
  weightDecay: number;
  saveSteps: number;
  evalSteps: number;
  loggingSteps: number;
  saveTotalLimit: number;
  resumeFromCheckpoint: boolean;
  seed: number;
  candidateAdapterName: string;
  outputDir: string;
  datasetRepoOrPath: string;
  datasetVersion: string;
  useGradientCheckpointing: boolean;
}

export interface TrainingLogPoint {
  step: number;
  epoch?: number;
  loss?: number;
  evalLoss?: number;
  learningRate?: number;
}

export interface ImportedTrainingRun {
  fileName: string;
  importedAt: string;
  totalSteps: number;
  points: TrainingLogPoint[];
  finalTrainLoss?: number;
  bestEvalLoss?: number;
  bestCheckpoint?: string;
  rawSource: string;
}

export interface BenchmarkTaskResult {
  taskId: string;
  passed: boolean;
  errorType?:
    | 'none'
    | 'syntax_error'
    | 'runtime_error'
    | 'assertion_error'
    | 'timeout'
    | 'extraction_error'
    | 'empty_output'
    | 'sandbox_unavailable';
  message?: string;
  generationTimeS?: number;
  extractedPreview?: string;
}

export interface ImportedEvalReport {
  id: string;
  label: string;
  role: 'base' | 'existing_adapter' | 'candidate_adapter';
  fileName: string;
  importedAt: string;
  modelName: string;
  adapterName?: string;
  benchmarkVersion: string;
  datasetVersion: string;
  timeoutS?: number;
  sandboxMode?: string;
  harnessStatus?: 'HEALTHY' | 'BROKEN_HARNESS' | 'SANDBOX_UNAVAILABLE' | 'UNKNOWN';
  totalTasks: number;
  passedTasks: number;
  failedTasks: number;
  passAt1: number;
  avgGenerationTimeS?: number;
  errorCounts: Record<string, number>;
  tasks: BenchmarkTaskResult[];
}

export interface PublishApproval {
  diagnosticCompleted: boolean;
  realEvalVerified: boolean;
  existingAdapterUntouched: boolean;
  licenseAttributionChecked: boolean;
  privateRepoDefault: boolean;
  explicitOverwriteConfirmed: boolean;
  targetRepoId: string;
  exportFormat: 'adapter_only' | 'merged_fp16' | 'both';
}

export interface FactoryState {
  baseModelId: string;
  protectedAdapter: ProtectedArtifact;
  candidateAdapterName: string;
  diagnosticChecks: DiagnosticCheckItem[];
  importedDiagnosticReport: UnifiedDiagnosticReport | null;
  diagnosticSampleInput: string;
  diagnosticSampleOutput: string;
  diagnosticSamplePrompt: string;
  datasetOptions: DatasetPipelineOptions;
  computeChecklists: Record<string, ComputeChecklist>;
  verifiedComputeReport: VerifiedComputeReport | null;
  loraConfig: LoraConfig;
  importedTrainingRun: ImportedTrainingRun | null;
  importedEvalReports: {
    base: ImportedEvalReport | null;
    existing_adapter: ImportedEvalReport | null;
    candidate_adapter: ImportedEvalReport | null;
  };
  publishApproval: PublishApproval;
  realEndpointUrl: string;
  savedAt: string;
}
