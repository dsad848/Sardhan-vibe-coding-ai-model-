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

export type CheckStatus = 'pending' | 'pass' | 'issue';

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
  id:
    | 'dataset_format'
    | 'prompt_construction'
    | 'code_extraction'
    | 'syntax_runtime'
    | 'unit_test_harness'
    | 'model_adapter_loading';
  title: string;
  summary: string;
  status: CheckStatus;
  findings: string;
  rootCauseHint: string;
  remediation: string;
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
  errorType?: 'none' | 'syntax_error' | 'runtime_error' | 'assertion_error' | 'timeout' | 'extraction_error' | 'empty_output';
  message?: string;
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
  totalTasks: number;
  passedTasks: number;
  passAt1: number;
  errorCounts: Record<string, number>;
  tasks: BenchmarkTaskResult[];
}

export interface PublishApproval {
  diagnosticCompleted: boolean;
  realEvalVerified: boolean;
  existingAdapterUntouched: boolean;
  licenseAttributionChecked: boolean;
  privateRepoDefault: boolean;
  targetRepoId: string;
  exportFormat: 'adapter_only' | 'merged_fp16' | 'both';
}

export interface FactoryState {
  baseModelId: string;
  protectedAdapter: ProtectedArtifact;
  candidateAdapterName: string;
  diagnosticChecks: DiagnosticCheckItem[];
  diagnosticSampleInput: string;
  diagnosticSampleOutput: string;
  diagnosticSamplePrompt: string;
  datasetOptions: DatasetPipelineOptions;
  computeChecklists: Record<string, ComputeChecklist>;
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
