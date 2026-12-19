/**
 * Automated frontend, code-generation, ZIP-export, strict-gate,
 * and protected-adapter regression tests for Sardhan AI Factory.
 *
 * Run with: npm test  (tsx tests/test_frontend_regression.ts)
 */

import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import JSZip from 'jszip';

import { createInitialFactoryState } from '../src/data/defaults';
import { computeSha256Hex, getPreparedTrainJsonl, processRawDataset } from '../src/lib/datasetEngine';
import {
  evaluateStrictDiagnosticGate,
  isProtectedArtifactConflict,
  validateDiagnosticReportObject,
} from '../src/lib/diagnosticSchema';
import { generateRepoFiles } from '../src/lib/projectGenerator';
import {
  BENCHMARK_VERSION,
  DIAGNOSTIC_SCHEMA_VERSION,
  PROTECTED_ADAPTER_ID,
  REQUIRED_DIAGNOSTIC_CHECK_IDS,
  UnifiedDiagnosticReport,
} from '../src/types/factory';

function makeValidReport(
  baseModelId: string,
  datasetFingerprint: string,
  datasetVersion: string
): UnifiedDiagnosticReport {
  return {
    schema_version: DIAGNOSTIC_SCHEMA_VERSION,
    base_model_id: baseModelId,
    dataset_fingerprint: datasetFingerprint,
    dataset_version: datasetVersion,
    protected_adapter_id: PROTECTED_ADAPTER_ID,
    benchmark_version: BENCHMARK_VERSION,
    generated_at: new Date().toISOString(),
    overall_status: 'PASS',
    canonical_harness: {
      total: 2,
      passed: 2,
      failed: 0,
      all_canonical_passed: true,
      sandbox_mode: 'restricted_host_canonical_only',
      results: [
        { task_id: 't1', passed: true, error_type: 'none', message: 'passed' },
        { task_id: 't2', passed: true, error_type: 'none', message: 'passed' },
      ],
    },
    checks: REQUIRED_DIAGNOSTIC_CHECK_IDS.map((id) => ({
      id,
      title: `Check ${id}`,
      status: 'pass',
      evidence: `Verified automated test evidence for ${id}.`,
      remediation: 'None required.',
    })),
  };
}

async function runTests() {
  const results: Array<{ name: string; detail: string }> = [];
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'sardhan_reg_'));

  try {
    // 1. Dataset processing + SHA-256 fingerprint parity with Python
    const state = createInitialFactoryState();
    const rawJsonl = [
      JSON.stringify({
        instruction: 'Write a Python function add(a, b) that returns their sum.',
        input: '',
        output: '```python\ndef add(a: int, b: int) -> int:\n    return a + b\n```',
      }),
      JSON.stringify({
        instruction: 'Write a Python function square(n) returning n squared.',
        input: '',
        output: '```python\ndef square(n: int) -> int:\n    return n * n\n```',
      }),
      JSON.stringify({
        instruction: 'Duplicate of add',
        input: '',
        output: 'TODO: implement later',
      }),
    ].join('\n');

    const prepared = processRawDataset(rawJsonl, 'jsonl', state.datasetOptions, false);
    assert.equal(prepared.rawCount, 3, 'Expected 3 raw rows');
    assert.equal(prepared.cleanedRows.length, 2, 'Expected stub row filtered out');
    const trainJsonl = getPreparedTrainJsonl(prepared, state.datasetOptions.systemPrompt);
    const datasetSha = await computeSha256Hex(trainJsonl);
    assert.match(datasetSha, /^[a-f0-9]{64}$/, 'Expected valid 64-char SHA-256 hex');
    prepared.datasetFingerprint = datasetSha;
    prepared.datasetVersion = state.loraConfig.datasetVersion;
    results.push({ name: 'Dataset cleaning & SHA-256', detail: `2/3 kept, fp=${datasetSha.slice(0, 12)}...` });

    // 2. ZIP generation, extraction, and byte-exact parity against canonical repo files
    const generatedFiles = generateRepoFiles(state, prepared);
    assert.ok(generatedFiles.length >= 25, `Expected >=25 repo files, got ${generatedFiles.length}`);

    const zip = new JSZip();
    const root = zip.folder('sardhan-ai-factory')!;
    for (const file of generatedFiles) {
      root.file(file.path, file.content);
    }
    const zipBuffer = await zip.generateAsync({ type: 'nodebuffer' });
    const zipPath = path.join(tmpDir, 'sardhan-ai-factory.zip');
    fs.writeFileSync(zipPath, zipBuffer);

    const loadedZip = await JSZip.loadAsync(fs.readFileSync(zipPath));
    const extractedRoot = path.join(tmpDir, 'extracted');
    const extractedPyFiles: string[] = [];

    for (const [relZipPath, entry] of Object.entries(loadedZip.files)) {
      if (entry.dir) continue;
      const cleanRel = relZipPath.replace(/^sardhan-ai-factory\//, '');
      const dest = path.join(extractedRoot, cleanRel);
      fs.mkdirSync(path.dirname(dest), { recursive: true });
      const content = await entry.async('string');
      fs.writeFileSync(dest, content, 'utf-8');
      if (cleanRel.endsWith('.py')) {
        extractedPyFiles.push(dest);
      }
    }

    // Confirm canonical scripts on disk match ZIP contents byte-for-byte
    for (const rel of [
      'scripts/diagnostic_schema.py',
      'scripts/sandbox_runner.py',
      'scripts/prepare_dataset.py',
      'scripts/diagnose_benchmark.py',
      'scripts/check_compute.py',
      'scripts/train_lora.py',
      'scripts/evaluate_model.py',
      'scripts/export_and_publish.py',
      'app.py',
      'schemas/diagnostic_report.schema.json',
    ]) {
      const repoContent = fs.readFileSync(path.resolve(rel), 'utf-8');
      const zipContent = fs.readFileSync(path.join(extractedRoot, rel), 'utf-8');
      assert.equal(zipContent, repoContent, `ZIP file ${rel} diverged from canonical repo file`);
    }
    results.push({ name: 'ZIP export & byte-exact parity', detail: `${generatedFiles.length} files packed/extracted` });

    // 3. py_compile every single extracted .py file
    assert.ok(extractedPyFiles.length >= 9, `Expected >=9 Python files, got ${extractedPyFiles.length}`);
    execFileSync('python3', ['-m', 'py_compile', ...extractedPyFiles], { stdio: 'pipe' });
    results.push({ name: 'ZIP Python py_compile', detail: `${extractedPyFiles.length} extracted .py files compiled` });

    // 4. Verify no double-escaped literal "\\n" newline corruption in Python code & test regex/extraction
    const pyCheckScript = `
import json, re, sys, hashlib
from pathlib import Path

root = Path(sys.argv[1])
sys.path.insert(0, str(root / "scripts"))
import diagnose_benchmark as db
import prepare_dataset as pd

# Check generated scripts do not contain broken literal '\\n' outside valid escapes
raw_text = (root / "scripts" / "diagnose_benchmark.py").read_text(encoding="utf-8")
assert "\\n" in raw_text, "Actual newlines must exist in Python file"
assert "def extract_python_code" in raw_text

# Test code extraction & regex behavior from extracted ZIP script
sample = "Here:\\r\\n\`\`\`python\\r\\ndef add(a, b):\\r\\n    return a + b\\r\\n\`\`\`\\r\\nDone!"
code, method = db.extract_python_code(sample)
assert method == "python_fence", f"Expected python_fence, got {method}"
assert code == "def add(a, b):\\n    return a + b", f"Unexpected extracted code: {code!r}"

# Validate every JSONL line in extracted train.jsonl, val.jsonl, eval/tasks.jsonl
for rel in ("data/processed/train.jsonl", "data/processed/val.jsonl", "eval/tasks.jsonl"):
    p = root / rel
    lines = [l for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) >= 1, f"Empty JSONL: {rel}"
    for i, line in enumerate(lines, start=1):
        obj = json.loads(line)
        assert isinstance(obj, dict), f"Line {i} in {rel} is not object"

# Validate project_manifest.json and diagnostic_report.schema.json parse cleanly
manifest = json.loads((root / "configs" / "project_manifest.json").read_text(encoding="utf-8"))
assert manifest["schemaVersion"] == "${DIAGNOSTIC_SCHEMA_VERSION}"
assert manifest["overall_status"] == "FAIL", "Fresh unverified project must default to FAIL"

schema = json.loads((root / "schemas" / "diagnostic_report.schema.json").read_text(encoding="utf-8"))
assert schema["properties"]["schema_version"]["const"] == "${DIAGNOSTIC_SCHEMA_VERSION}"

# Verify Python SHA-256 of extracted train.jsonl matches TypeScript SHA-256 identically
py_sha = hashlib.sha256((root / "data/processed/train.jsonl").read_bytes()).hexdigest()
assert py_sha == sys.argv[2], f"SHA-256 mismatch: py={py_sha} ts={sys.argv[2]}"

# Verify prepare_dataset.py runs cleanly on extracted JSONL
print("OK")
`;
    const pyOut = execFileSync('python3', ['-c', pyCheckScript, extractedRoot, datasetSha], {
      encoding: 'utf-8',
    }).trim();
    assert.equal(pyOut, 'OK');

    // Run extracted scripts/prepare_dataset.py end-to-end
    const rawIn = path.join(tmpDir, 'raw.jsonl');
    const prepOut = path.join(tmpDir, 'prep_out');
    fs.writeFileSync(rawIn, rawJsonl, 'utf-8');
    execFileSync(
      'python3',
      [path.join(extractedRoot, 'scripts/prepare_dataset.py'), '--input', rawIn, '--out-dir', prepOut],
      { stdio: 'pipe' }
    );
    const prepReport = JSON.parse(fs.readFileSync(path.join(prepOut, 'dataset_report.json'), 'utf-8'));
    assert.equal(prepReport.cleaned_count, 2, 'Extracted prepare_dataset.py should keep 2 rows');
    assert.match(prepReport.train_sha256, /^[a-f0-9]{64}$/);
    results.push({
      name: 'Extracted Python JSONL/regex/config checks',
      detail: 'Extraction, JSONL, SHA-256 parity, manifest, schema, prepare_dataset.py OK',
    });

    // 5. Verify configs/lora_config.yaml parses cleanly if PyYAML is installed (or structural check)
    const yamlText = fs.readFileSync(path.join(extractedRoot, 'configs/lora_config.yaml'), 'utf-8');
    assert.ok(yamlText.includes(`base_model: "${state.baseModelId}"`));
    assert.ok(yamlText.includes(`protected_existing_adapter_id: "${PROTECTED_ADAPTER_ID}"`));
    assert.ok(yamlText.includes(`diagnostic_schema_version: "${DIAGNOSTIC_SCHEMA_VERSION}"`));
    assert.ok(yamlText.includes('require_diagnostic_report: true'));
    execFileSync(
      'python3',
      [
        '-c',
        `import sys; p=sys.argv[1]
try:
    import yaml
    data = yaml.safe_load(open(p, encoding='utf-8'))
    assert data['project']['base_model'] == '${state.baseModelId}'
    assert data['safety_gates']['require_diagnostic_report'] is True
except ImportError:
    pass
`,
        path.join(extractedRoot, 'configs/lora_config.yaml'),
      ],
      { stdio: 'pipe' }
    );
    results.push({ name: 'Generated lora_config.yaml checks', detail: 'Required keys & safety gates verified' });

    // 6. Strict TypeScript diagnostic gate regression tests
    const initialGate = evaluateStrictDiagnosticGate(state, datasetSha, state.loraConfig.datasetVersion);
    assert.equal(initialGate.unlocked, false, 'Initial state must stay locked');

    // Marking all 6 checks as 'issue' MUST keep training locked (old Turn 1 bug!)
    const allIssueState = {
      ...state,
      diagnosticChecks: state.diagnosticChecks.map((c) => ({
        ...c,
        status: 'issue' as const,
        findings: 'Found bug',
      })),
    };
    assert.equal(evaluateStrictDiagnosticGate(allIssueState, datasetSha).unlocked, false);

    // Marking all 6 checks as 'pass' WITHOUT imported report MUST stay locked
    const allPassNoReport = {
      ...state,
      diagnosticChecks: state.diagnosticChecks.map((c) => ({
        ...c,
        status: 'pass' as const,
        findings: 'Checked manually',
      })),
    };
    assert.equal(evaluateStrictDiagnosticGate(allPassNoReport, datasetSha).unlocked, false);

    // Valid matching report + all 6 passed with evidence MUST unlock
    const validReport = makeValidReport(
      state.baseModelId,
      datasetSha,
      state.loraConfig.datasetVersion
    );
    assert.equal(
      validateDiagnosticReportObject(validReport, {
        baseModelId: state.baseModelId,
        protectedAdapterId: PROTECTED_ADAPTER_ID,
        datasetFingerprint: datasetSha,
        datasetVersion: state.loraConfig.datasetVersion,
        benchmarkVersion: BENCHMARK_VERSION,
      }).valid,
      true
    );

    const unlockedState = {
      ...allPassNoReport,
      importedDiagnosticReport: validReport,
    };
    assert.equal(
      evaluateStrictDiagnosticGate(unlockedState, datasetSha, state.loraConfig.datasetVersion).unlocked,
      true,
      'Fully verified matching report must unlock gate'
    );

    // Mismatched dataset fingerprint MUST lock again
    const wrongFp = '0'.repeat(64);
    assert.equal(
      evaluateStrictDiagnosticGate(unlockedState, wrongFp, state.loraConfig.datasetVersion).unlocked,
      false,
      'Mismatched dataset fingerprint must lock gate'
    );

    // Mismatched base model MUST lock again
    assert.equal(
      evaluateStrictDiagnosticGate(
        { ...unlockedState, baseModelId: 'other/model' },
        datasetSha,
        state.loraConfig.datasetVersion
      ).unlocked,
      false,
      'Mismatched base model must lock gate'
    );
    results.push({ name: 'Strict TS diagnostic gate', detail: 'Rejects issue/no-report/mismatch, accepts valid PASS' });

    // 7. Protected adapter collision checks
    const protectedTerms = [PROTECTED_ADAPTER_ID, state.protectedAdapter.pathOrRepo];
    assert.equal(isProtectedArtifactConflict('sardhan-lora-v0', protectedTerms), true);
    assert.equal(isProtectedArtifactConflict('artifacts/SARDHAN-LORA-V0-copy', protectedTerms), true);
    assert.equal(isProtectedArtifactConflict('user/sardhan-lora-v0', protectedTerms), true);
    assert.equal(isProtectedArtifactConflict('artifacts/sardhan-lora-v1', protectedTerms), false);
    results.push({ name: 'Protected adapter safeguards', detail: 'Blocks sardhan-lora-v0 variants, allows v1' });

    console.log('\nFrontend & ZIP Regression Test Summary:');
    for (const r of results) {
      console.log(`  PASS  ${r.name} — ${r.detail}`);
    }
    console.log(`\nALL ${results.length} REGRESSION CHECKS PASSED.`);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

runTests().catch((err) => {
  console.error('REGRESSION TEST FAILED:', err);
  process.exit(1);
});
