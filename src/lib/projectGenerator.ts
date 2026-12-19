import JSZip from 'jszip';
import { DEFAULT_EVAL_TASKS_JSONL, getBaseModel } from '../data/defaults';
import {
  BENCHMARK_VERSION,
  DIAGNOSTIC_SCHEMA_VERSION,
  FactoryState,
  PROTECTED_ADAPTER_ID,
  PreparedDatasetResult,
} from '../types/factory';
import { getPreparedTrainJsonl, getPreparedValJsonl } from './datasetEngine';
import { evaluateStrictDiagnosticGate } from './diagnosticSchema';
import { CANONICAL_TEMPLATE_FILES } from './generatedTemplates';
import { triggerTextDownload } from './importers';

export interface GeneratedRepoFile {
  path: string;
  language: string;
  description: string;
  content: string;
}

function buildLoraYaml(state: FactoryState): string {
  const c = state.loraConfig;
  const protectedPaths = Array.from(
    new Set([
      state.protectedAdapter.pathOrRepo,
      `artifacts/${PROTECTED_ADAPTER_ID}-protected`,
      PROTECTED_ADAPTER_ID,
      state.protectedAdapter.name,
    ])
  ).filter((p) => p.trim().length > 0);

  return `# Sardhan AI Factory — LoRA fine-tuning configuration
# Generated from browser workbench. Verify free GPU compute quota before running.

project:
  name: "sardhan-ai-factory"
  base_model: "${state.baseModelId}"
  protected_existing_adapter_id: "${state.protectedAdapter.name}"
  protected_existing_adapter: "${state.protectedAdapter.pathOrRepo}"
  candidate_adapter_name: "${c.candidateAdapterName}"
  output_dir: "${c.outputDir}"
  dataset_dir: "${c.datasetRepoOrPath}"
  dataset_version: "${c.datasetVersion}"
  benchmark_version: "${BENCHMARK_VERSION}"
  diagnostic_schema_version: "${DIAGNOSTIC_SCHEMA_VERSION}"
  seed: ${c.seed}

safety_gates:
  require_diagnostic_report: true
  forbid_overwrite_paths:
${protectedPaths.map((p) => `    - "${p}"`).join('\n')}

lora:
  r: ${c.rank}
  lora_alpha: ${c.alpha}
  lora_dropout: ${c.dropout}
  bias: "none"
  task_type: "CAUSAL_LM"
  target_modules:
${c.targetModules.map((m) => `    - "${m}"`).join('\n')}

quantization:
  mode: "${c.quantization}" # none_fp16 | none_bf16 | 4bit_nf4

training:
  learning_rate: ${c.learningRate}
  per_device_train_batch_size: ${c.batchSize}
  gradient_accumulation_steps: ${c.gradAccumSteps}
  num_train_epochs: ${c.epochs}
  max_seq_length: ${c.maxSeqLength}
  lr_scheduler_type: "${c.lrScheduler}"
  warmup_ratio: ${c.warmupRatio}
  weight_decay: ${c.weightDecay}
  gradient_checkpointing: ${c.useGradientCheckpointing ? 'true' : 'false'}
  logging_steps: ${c.loggingSteps}
  eval_steps: ${c.evalSteps}
  save_steps: ${c.saveSteps}
  save_total_limit: ${c.saveTotalLimit}
  resume_from_checkpoint: ${c.resumeFromCheckpoint ? 'true' : 'false'}
`;
}

function buildReadmeMd(
  state: FactoryState,
  preparedDataset: PreparedDatasetResult | null
): string {
  const model = getBaseModel(state.baseModelId);
  const gate = evaluateStrictDiagnosticGate(
    state,
    preparedDataset?.datasetFingerprint,
    state.loraConfig.datasetVersion
  );

  const computeStatus = state.verifiedComputeReport
    ? `${state.verifiedComputeReport.provider_name} — CUDA: ${state.verifiedComputeReport.cuda_available ? 'Yes' : 'No'}, Compatible: ${state.verifiedComputeReport.training_compatible ? 'Yes' : 'No'}`
    : 'Not verified yet (run python3 scripts/check_compute.py on target host)';

  return `# Sardhan AI Factory

Browser-prepared, GitHub-ready LoRA fine-tuning repository for **Sardhan AI** — a Python coding assistant built by fine-tuning \`${model.id}\` (${model.license}).

No Google Colab. No paid APIs, paid cloud services, or paid GPU compute.

## Honest Project Status
- **Base model:** \`${model.id}\` (${model.paramsB}B params, ${model.license})
- **Protected existing adapter (read-only):** \`${state.protectedAdapter.name}\` (\`${state.protectedAdapter.pathOrRepo}\`)
- **Next candidate adapter:** \`${state.loraConfig.candidateAdapterName}\` -> \`${state.loraConfig.outputDir}\`
- **Dataset version:** \`${state.loraConfig.datasetVersion}\`
- **Dataset fingerprint (SHA-256):** \`${preparedDataset?.datasetFingerprint ?? 'NOT_PREPARED'}\`
- **Benchmark version:** \`${BENCHMARK_VERSION}\`
- **Diagnostic schema version:** \`${DIAGNOSTIC_SCHEMA_VERSION}\`
- **Strict diagnostic gate:** **${gate.unlocked ? 'UNLOCKED (verified PASS)' : 'LOCKED'}** (${gate.passedCount}/6 passed, ${gate.issueCount} issue, ${gate.failCount} fail, ${gate.pendingCount} pending)
- **Verified compute report:** ${computeStatus}
- **Training run imported:** ${state.importedTrainingRun ? `Yes (${state.importedTrainingRun.fileName})` : 'No — not yet run or verified'}

## Quick Start (Free CPU / Android Termux)
\`\`\`bash
pip install -r requirements-dev.txt
python3 -m py_compile app.py scripts/*.py tests/*.py
python3 tests/test_pipeline.py
python3 tests/test_diagnostic_gate.py
python3 tests/test_security.py
python3 scripts/diagnose_benchmark.py --check-harness-only
python3 scripts/prepare_dataset.py --input data/raw/dataset.jsonl --out-dir ${state.loraConfig.datasetRepoOrPath} --dataset-version ${state.loraConfig.datasetVersion}
python3 scripts/diagnose_benchmark.py --dataset ${state.loraConfig.datasetRepoOrPath}/train.jsonl --dataset-version ${state.loraConfig.datasetVersion}
python3 scripts/check_compute.py
\`\`\`

## Training & Evaluation (Only on Verified Free CUDA Compute)
\`\`\`bash
pip install -r requirements.txt
python3 scripts/train_lora.py --dry-run
python3 scripts/train_lora.py
python3 scripts/evaluate_model.py --base-model ${state.baseModelId} --out reports/eval_base.json
python3 scripts/evaluate_model.py --base-model ${state.baseModelId} --adapter ${state.loraConfig.outputDir}/final_adapter --out reports/eval_candidate.json
\`\`\`

Untrusted model-generated code execution requires **Docker**. When Docker is unavailable, \`evaluate_model.py\` disables untrusted host execution by default and records \`sandbox_unavailable\`.

## Directory Layout
- \`schemas/diagnostic_report.schema.json\` — Unified versioned JSON Schema (${DIAGNOSTIC_SCHEMA_VERSION})
- \`configs/lora_config.yaml\` — Single source of truth for LoRA & safety gates
- \`configs/project_manifest.json\` — Exported workbench state & strict gate evaluation
- \`scripts/diagnostic_schema.py\` — Shared stdlib schema validator & protected-adapter path guards
- \`scripts/sandbox_runner.py\` — Docker sandbox runner (with restricted-host fallback for trusted canonical checks only)
- \`scripts/prepare_dataset.py\` — Cleans CSV/JSON/JSONL, strips stubs, deduplicates, hashes SHA-256, splits train/val
- \`scripts/diagnose_benchmark.py\` — Runs 6-point diagnostic and emits \`reports/diagnostic_report.json\`
- \`scripts/check_compute.py\` — Detects real CUDA/VRAM/bf16/disk eligibility and writes \`reports/compute_report.json\`
- \`scripts/train_lora.py\` — Strict-gated PEFT/TRL training with checkpoint resume & \`run_manifest.json\`
- \`scripts/evaluate_model.py\` — Reproducible base vs adapter evaluation with full error breakdown
- \`scripts/export_and_publish.py\` — Adapter/tokenizer export with dry-run default & explicit overwrite/publish confirmations
- \`app.py\` — Mobile-friendly Gradio chat UI (HF CPU / optional ZeroGPU Spaces)
- \`eval/tasks.jsonl\` — Transparent starter Python unit-test suite (${BENCHMARK_VERSION})
- \`tests/\` — Unit, strict-gate, and security regression tests
- \`docs/\` — Android setup, free compute guide, diagnostic schema, and security model
- \`artifacts/PROTECTED_ADAPTER.md\` — Permanent read-only lock documentation for \`${PROTECTED_ADAPTER_ID}\`
`;
}

function buildGitignore(): string {
  return `# Secrets & tokens
.env
*.token

# Python caches
__pycache__/
*.py[cod]
.pytest_cache/

# Heavy model weights & checkpoints (keep protected adapter metadata tracked)
artifacts/*/checkpoint-*
artifacts/*/final_adapter/*.safetensors
exports/
data/raw/*.jsonl
data/processed/*.jsonl
reports/*.tmp
`;
}

function buildProtectedAdapterMd(state: FactoryState): string {
  return `# Protected Existing Adapter (Read-Only)

- **Adapter ID:** \`${state.protectedAdapter.name}\`
- **Path / Repo:** \`${state.protectedAdapter.pathOrRepo}\`
- **Lock status:** **PERMANENTLY READ-ONLY — NEVER OVERWRITE, MODIFY, OR DELETE**

## Enforcement Layers
1. Browser workbench blocks candidate adapter names and output directories that overlap \`${PROTECTED_ADAPTER_ID}\` or \`${state.protectedAdapter.pathOrRepo}\`.
2. \`scripts/diagnostic_schema.py\` exposes \`assert_not_protected_path()\` using normalized and symlink-resolved comparisons.
3. \`scripts/train_lora.py\` checks \`output_dir\`, \`final_adapter\`, \`candidate_adapter_name\`, and \`resume_from_checkpoint\`.
4. \`scripts/export_and_publish.py\` checks \`--export-dir\`, \`merged_model\`, and \`--repo-id\` before writing or uploading.

${state.protectedAdapter.notes}
`;
}

export function generateRepoFiles(
  state: FactoryState,
  preparedDataset: PreparedDatasetResult | null
): GeneratedRepoFile[] {
  const gate = evaluateStrictDiagnosticGate(
    state,
    preparedDataset?.datasetFingerprint,
    state.loraConfig.datasetVersion
  );

  // Start with byte-exact canonical files from src/lib/generatedTemplates.ts
  // (eliminating all JS template-string escaping bugs permanently).
  const byPath = new Map<string, GeneratedRepoFile>();
  for (const tpl of CANONICAL_TEMPLATE_FILES) {
    byPath.set(tpl.path, { ...tpl });
  }

  // Override / add dynamic project-specific files using safe serializers (JSON.stringify / clean YAML).
  byPath.set('README.md', {
    path: 'README.md',
    language: 'markdown',
    description: 'Project overview, honest status, strict gate state, and quick start instructions.',
    content: buildReadmeMd(state, preparedDataset),
  });

  byPath.set('configs/lora_config.yaml', {
    path: 'configs/lora_config.yaml',
    language: 'yaml',
    description: 'Live-synced LoRA configuration and protected adapter safety gates.',
    content: buildLoraYaml(state),
  });

  byPath.set('configs/project_manifest.json', {
    path: 'configs/project_manifest.json',
    language: 'json',
    description: 'Exported workbench manifest (schema version, strict gate status, artifact locks).',
    content: JSON.stringify(
      {
        schemaVersion: DIAGNOSTIC_SCHEMA_VERSION,
        benchmarkVersion: BENCHMARK_VERSION,
        baseModelId: state.baseModelId,
        protectedAdapter: state.protectedAdapter,
        candidateAdapterName: state.loraConfig.candidateAdapterName,
        datasetVersion: state.loraConfig.datasetVersion,
        datasetFingerprint: preparedDataset?.datasetFingerprint ?? null,
        overall_status: gate.unlocked ? 'PASS' : 'FAIL',
        strictGate: gate,
        diagnosticChecks: state.diagnosticChecks.map((c) => ({
          id: c.id,
          status: c.status,
          evidence: c.findings,
        })),
        verifiedComputeReport: state.verifiedComputeReport,
        trainingImported: Boolean(state.importedTrainingRun),
        publishApproval: state.publishApproval,
        exportedAt: new Date().toISOString(),
      },
      null,
      2
    ) + '\n',
  });

  byPath.set('eval/tasks.jsonl', {
    path: 'eval/tasks.jsonl',
    language: 'jsonl',
    description: `Starter transparent Python unit-test suite (${BENCHMARK_VERSION}).`,
    content: DEFAULT_EVAL_TASKS_JSONL.map((t) => JSON.stringify(t)).join('\n') + '\n',
  });

  byPath.set('artifacts/PROTECTED_ADAPTER.md', {
    path: 'artifacts/PROTECTED_ADAPTER.md',
    language: 'markdown',
    description: `Read-only protection policy for ${PROTECTED_ADAPTER_ID}.`,
    content: buildProtectedAdapterMd(state),
  });

  byPath.set('.gitignore', {
    path: '.gitignore',
    language: 'text',
    description: 'Prevents committing tokens, caches, and heavy checkpoints to Git.',
    content: buildGitignore(),
  });

  // Include cleaned dataset splits ONLY when user explicitly loaded non-empty real data
  if (preparedDataset && preparedDataset.cleanedRows.length > 0 && !preparedDataset.isSampleFixture) {
    byPath.set('data/processed/train.jsonl', {
      path: 'data/processed/train.jsonl',
      language: 'jsonl',
      description: `Prepared training split (${preparedDataset.trainRows.length} rows).`,
      content: getPreparedTrainJsonl(preparedDataset, state.datasetOptions.systemPrompt),
    });
    byPath.set('data/processed/val.jsonl', {
      path: 'data/processed/val.jsonl',
      language: 'jsonl',
      description: `Prepared validation split (${preparedDataset.valRows.length} rows).`,
      content: getPreparedValJsonl(preparedDataset, state.datasetOptions.systemPrompt),
    });
  }

  return Array.from(byPath.values());
}

export async function downloadRepoZip(
  state: FactoryState,
  preparedDataset: PreparedDatasetResult | null
): Promise<number> {
  const zip = new JSZip();
  const root = zip.folder('sardhan-ai-factory');
  const files = generateRepoFiles(state, preparedDataset);
  for (const file of files) {
    root?.file(file.path, file.content);
  }
  const blob = await zip.generateAsync({ type: 'blob' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = 'sardhan-ai-factory.zip';
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1500);
  return files.length;
}

export { triggerTextDownload };
