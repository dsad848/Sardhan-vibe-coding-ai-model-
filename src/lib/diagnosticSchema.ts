import {
  BENCHMARK_VERSION,
  DIAGNOSTIC_SCHEMA_VERSION,
  DiagnosticCheckId,
  DiagnosticCheckItem,
  DiagnosticGateEvaluation,
  FactoryState,
  REQUIRED_DIAGNOSTIC_CHECK_IDS,
  UnifiedDiagnosticReport,
} from '../types/factory';

export interface ExpectedReportIdentity {
  baseModelId: string;
  protectedAdapterId: string;
  datasetFingerprint?: string;
  datasetVersion?: string;
  benchmarkVersion?: string;
}

const VALID_CHECK_STATUSES = new Set(['pending', 'pass', 'issue', 'fail']);
const VALID_SANDBOX_MODES = new Set(['docker', 'restricted_host_canonical_only', 'unavailable']);
const SHA256_RE = /^[a-f0-9]{64}$/i;

export function isProtectedArtifactConflict(candidate: string, protectedValues: string[]): boolean {
  const normCandidate = candidate.trim().toLowerCase().replace(/\\/g, '/').replace(/\/+$/, '');
  if (!normCandidate) return false;
  for (const val of protectedValues) {
    const normVal = val.trim().toLowerCase().replace(/\\/g, '/').replace(/\/+$/, '');
    if (!normVal) continue;
    if (normCandidate === normVal || normCandidate.includes(normVal)) {
      return true;
    }
  }
  return false;
}

export function validateDiagnosticReportObject(
  input: unknown,
  expected?: ExpectedReportIdentity
): { valid: boolean; errors: string[]; report: UnifiedDiagnosticReport | null } {
  const errors: string[] = [];

  if (!input || typeof input !== 'object' || Array.isArray(input)) {
    return { valid: false, errors: ['Report root must be a JSON object.'], report: null };
  }

  const obj = input as Record<string, unknown>;

  if (obj.schema_version !== DIAGNOSTIC_SCHEMA_VERSION) {
    errors.push(
      `Unsupported schema_version: expected "${DIAGNOSTIC_SCHEMA_VERSION}", got ${JSON.stringify(obj.schema_version)}.`
    );
  }

  const requiredStrings = [
    'base_model_id',
    'dataset_fingerprint',
    'dataset_version',
    'protected_adapter_id',
    'benchmark_version',
    'generated_at',
  ] as const;

  for (const field of requiredStrings) {
    if (typeof obj[field] !== 'string' || !String(obj[field]).trim()) {
      errors.push(`Missing or empty required string field: ${field}.`);
    }
  }

  if (typeof obj.generated_at === 'string' && obj.generated_at.trim()) {
    const parsedTime = Date.parse(obj.generated_at);
    if (Number.isNaN(parsedTime)) {
      errors.push('generated_at must be a valid ISO-8601 timestamp.');
    }
  }

  if (obj.overall_status !== 'PASS' && obj.overall_status !== 'FAIL') {
    errors.push(`overall_status must be "PASS" or "FAIL", got ${JSON.stringify(obj.overall_status)}.`);
  }

  // Validate canonical_harness
  const harness = obj.canonical_harness as Record<string, unknown> | undefined;
  let canonicalPassed = false;
  if (!harness || typeof harness !== 'object' || Array.isArray(harness)) {
    errors.push('Missing or invalid canonical_harness object.');
  } else {
    const total = harness.total;
    const passed = harness.passed;
    const failed = harness.failed;
    const allPassed = harness.all_canonical_passed;
    const sandboxMode = harness.sandbox_mode;
    const results = harness.results;

    if (typeof total !== 'number' || !Number.isInteger(total) || total < 0) {
      errors.push('canonical_harness.total must be a non-negative integer.');
    }
    if (typeof passed !== 'number' || !Number.isInteger(passed) || passed < 0) {
      errors.push('canonical_harness.passed must be a non-negative integer.');
    }
    if (typeof failed !== 'number' || !Number.isInteger(failed) || failed < 0) {
      errors.push('canonical_harness.failed must be a non-negative integer.');
    }
    if (typeof total === 'number' && typeof passed === 'number' && typeof failed === 'number') {
      if (passed + failed !== total) {
        errors.push(`canonical_harness counts mismatch: passed (${passed}) + failed (${failed}) != total (${total}).`);
      }
    }
    if (typeof allPassed !== 'boolean') {
      errors.push('canonical_harness.all_canonical_passed must be a boolean.');
    }
    if (typeof sandboxMode !== 'string' || !VALID_SANDBOX_MODES.has(sandboxMode)) {
      errors.push(`canonical_harness.sandbox_mode must be one of docker, restricted_host_canonical_only, unavailable.`);
    }
    if (!Array.isArray(results)) {
      errors.push('canonical_harness.results must be an array.');
    } else if (typeof total === 'number' && results.length !== total) {
      errors.push(`canonical_harness.results length (${results.length}) does not match total (${total}).`);
    }
    canonicalPassed =
      allPassed === true && typeof total === 'number' && total > 0 && passed === total && failed === 0;
  }

  // Validate checks array (exact 6 required IDs, no duplicates)
  const checks = obj.checks;
  const seenIds = new Set<string>();
  let allChecksPass = true;
  if (!Array.isArray(checks)) {
    errors.push('checks must be an array of the 6 required diagnostic items.');
    allChecksPass = false;
  } else {
    for (const item of checks) {
      if (!item || typeof item !== 'object' || Array.isArray(item)) {
        errors.push('Each entry in checks must be an object.');
        allChecksPass = false;
        continue;
      }
      const c = item as Record<string, unknown>;
      const id = String(c.id ?? '');
      if (!REQUIRED_DIAGNOSTIC_CHECK_IDS.includes(id as DiagnosticCheckId)) {
        errors.push(`Unexpected diagnostic check id: ${JSON.stringify(id)}.`);
      }
      if (seenIds.has(id)) {
        errors.push(`Duplicate diagnostic check id: ${id}.`);
      }
      seenIds.add(id);

      if (typeof c.status !== 'string' || !VALID_CHECK_STATUSES.has(c.status)) {
        errors.push(`Check "${id}" has invalid status: ${JSON.stringify(c.status)}.`);
        allChecksPass = false;
      } else if (c.status !== 'pass') {
        allChecksPass = false;
      }
      if (typeof c.evidence !== 'string') {
        errors.push(`Check "${id}" must have a string evidence field.`);
      }
      if (typeof c.title !== 'string' || !c.title.trim()) {
        errors.push(`Check "${id}" must have a non-empty title.`);
      }
      if (typeof c.remediation !== 'string') {
        errors.push(`Check "${id}" must have a string remediation field.`);
      }
    }

    for (const reqId of REQUIRED_DIAGNOSTIC_CHECK_IDS) {
      if (!seenIds.has(reqId)) {
        errors.push(`Missing required diagnostic check: ${reqId}.`);
        allChecksPass = false;
      }
    }
  }

  // Consistency check: overall_status cannot claim PASS if checks or canonical harness failed
  if (obj.overall_status === 'PASS') {
    if (!allChecksPass) {
      errors.push('Report claims overall_status "PASS", but not all 6 checks have status "pass".');
    }
    if (!canonicalPassed) {
      errors.push('Report claims overall_status "PASS", but canonical_harness did not pass 100%.');
    }
    if (
      typeof obj.dataset_fingerprint === 'string' &&
      !SHA256_RE.test(obj.dataset_fingerprint)
    ) {
      errors.push(
        'Report claims overall_status "PASS", but dataset_fingerprint is not a valid 64-character SHA-256 hex digest.'
      );
    }
  }

  // Optional identity matching against active project state
  if (expected) {
    if (obj.base_model_id !== expected.baseModelId) {
      errors.push(
        `base_model_id mismatch: report has "${String(obj.base_model_id)}", expected "${expected.baseModelId}".`
      );
    }
    if (obj.protected_adapter_id !== expected.protectedAdapterId) {
      errors.push(
        `protected_adapter_id mismatch: report has "${String(obj.protected_adapter_id)}", expected "${expected.protectedAdapterId}".`
      );
    }
    const expBench = expected.benchmarkVersion ?? BENCHMARK_VERSION;
    if (obj.benchmark_version !== expBench) {
      errors.push(
        `benchmark_version mismatch: report has "${String(obj.benchmark_version)}", expected "${expBench}".`
      );
    }
    if (expected.datasetFingerprint && obj.dataset_fingerprint !== expected.datasetFingerprint) {
      errors.push(
        `dataset_fingerprint mismatch: report does not match the currently loaded dataset fingerprint.`
      );
    }
    if (expected.datasetVersion && obj.dataset_version !== expected.datasetVersion) {
      errors.push(
        `dataset_version mismatch: report has "${String(obj.dataset_version)}", expected "${expected.datasetVersion}".`
      );
    }
  }

  const valid = errors.length === 0;
  return {
    valid,
    errors,
    report: valid ? (obj as unknown as UnifiedDiagnosticReport) : null,
  };
}

export function buildUnifiedDiagnosticReport(
  state: FactoryState,
  datasetFingerprint?: string,
  datasetVersion?: string
): UnifiedDiagnosticReport {
  const imported = state.importedDiagnosticReport;
  const effectiveFingerprint =
    datasetFingerprint || imported?.dataset_fingerprint || 'MISSING_DATASET';
  const effectiveDatasetVersion =
    datasetVersion || state.loraConfig.datasetVersion || imported?.dataset_version || 'unversioned';

  const canonicalHarness = imported?.canonical_harness ?? {
    total: 0,
    passed: 0,
    failed: 0,
    all_canonical_passed: false,
    sandbox_mode: 'unavailable' as const,
    results: [],
  };

  const checks = state.diagnosticChecks.map((c: DiagnosticCheckItem) => ({
    id: c.id,
    title: c.title,
    status: c.status,
    evidence: c.findings.trim(),
    remediation: c.remediation,
  }));

  const allSixPassWithEvidence =
    checks.length === REQUIRED_DIAGNOSTIC_CHECK_IDS.length &&
    checks.every((c) => c.status === 'pass' && c.evidence.length > 0);
  const validFingerprint = SHA256_RE.test(effectiveFingerprint);
  const overallPass =
    allSixPassWithEvidence &&
    canonicalHarness.all_canonical_passed === true &&
    canonicalHarness.total > 0 &&
    validFingerprint;

  return {
    schema_version: DIAGNOSTIC_SCHEMA_VERSION,
    base_model_id: state.baseModelId,
    dataset_fingerprint: effectiveFingerprint,
    dataset_version: effectiveDatasetVersion,
    protected_adapter_id: state.protectedAdapter.name,
    benchmark_version: BENCHMARK_VERSION,
    generated_at: new Date().toISOString(),
    overall_status: overallPass ? 'PASS' : 'FAIL',
    canonical_harness: canonicalHarness,
    checks,
  };
}

/**
 * STRICT six-point diagnostic gate.
 * Marking a check as reviewed/issue/fail NEVER unlocks training.
 * Training unlocks ONLY when:
 *   1. All 6 diagnostic checks are status === "pass" with non-empty evidence
 *   2. Zero unresolved issues, failures, or pending checks exist
 *   3. An imported verified canonical benchmark report passed 100%
 *   4. The imported report passes full schema validation
 *   5. Model ID, protected adapter ID, benchmark version, dataset version & fingerprint match
 */
export function evaluateStrictDiagnosticGate(
  state: FactoryState,
  datasetFingerprint?: string,
  datasetVersion?: string
): DiagnosticGateEvaluation {
  const reasons: string[] = [];
  const checks = state.diagnosticChecks;

  let passedCount = 0;
  let issueCount = 0;
  let pendingCount = 0;
  let failCount = 0;
  let missingEvidenceCount = 0;

  for (const c of checks) {
    if (c.status === 'pass') {
      passedCount += 1;
      if (!c.findings.trim()) {
        missingEvidenceCount += 1;
      }
    } else if (c.status === 'issue') {
      issueCount += 1;
    } else if (c.status === 'fail') {
      failCount += 1;
    } else {
      pendingCount += 1;
    }
  }

  if (checks.length !== REQUIRED_DIAGNOSTIC_CHECK_IDS.length) {
    reasons.push(`Expected exactly ${REQUIRED_DIAGNOSTIC_CHECK_IDS.length} diagnostic checks.`);
  }
  if (pendingCount > 0) {
    reasons.push(`${pendingCount} diagnostic check(s) still pending.`);
  }
  if (issueCount > 0) {
    reasons.push(`${issueCount} unresolved diagnostic issue(s) must be fixed and re-verified as Passed.`);
  }
  if (failCount > 0) {
    reasons.push(`${failCount} diagnostic check(s) failed.`);
  }
  if (missingEvidenceCount > 0) {
    reasons.push(`${missingEvidenceCount} passed check(s) are missing written test evidence.`);
  }

  const imported = state.importedDiagnosticReport;
  let schemaValid = false;
  let identityMatches = false;
  let canonicalPassed = false;

  if (!imported) {
    reasons.push(
      'No verified diagnostic_report.json imported from scripts/diagnose_benchmark.py (canonical harness not verified).'
    );
  } else {
    const schemaCheck = validateDiagnosticReportObject(imported);
    schemaValid = schemaCheck.valid;
    if (!schemaCheck.valid) {
      reasons.push(...schemaCheck.errors.slice(0, 3));
    }

    const identityCheck = validateDiagnosticReportObject(imported, {
      baseModelId: state.baseModelId,
      protectedAdapterId: state.protectedAdapter.name,
      datasetFingerprint: datasetFingerprint && SHA256_RE.test(datasetFingerprint) ? datasetFingerprint : undefined,
      datasetVersion: state.loraConfig.datasetVersion || datasetVersion || undefined,
      benchmarkVersion: BENCHMARK_VERSION,
    });
    identityMatches = identityCheck.valid;
    if (schemaCheck.valid && !identityCheck.valid) {
      reasons.push(...identityCheck.errors.slice(0, 3));
    }

    canonicalPassed =
      imported.canonical_harness.all_canonical_passed === true &&
      imported.canonical_harness.total > 0 &&
      imported.canonical_harness.failed === 0;
    if (!canonicalPassed) {
      reasons.push('Canonical benchmark harness did not pass 100% in the imported report.');
    }

    if (imported.overall_status !== 'PASS') {
      reasons.push('Imported diagnostic_report.json has overall_status "FAIL".');
    }

    if (!SHA256_RE.test(imported.dataset_fingerprint)) {
      reasons.push('Imported diagnostic report is missing a valid SHA-256 dataset fingerprint.');
    }
  }

  if (datasetFingerprint && !SHA256_RE.test(datasetFingerprint)) {
    reasons.push('Active dataset does not have a valid SHA-256 fingerprint yet.');
  }

  const unlocked =
    passedCount === REQUIRED_DIAGNOSTIC_CHECK_IDS.length &&
    issueCount === 0 &&
    pendingCount === 0 &&
    failCount === 0 &&
    missingEvidenceCount === 0 &&
    schemaValid &&
    identityMatches &&
    canonicalPassed &&
    imported?.overall_status === 'PASS';

  return {
    unlocked,
    reasons,
    passedCount,
    issueCount,
    pendingCount,
    failCount,
    missingEvidenceCount,
    canonicalPassed,
    schemaValid,
    identityMatches,
  };
}
