import {
  BenchmarkTaskResult,
  ImportedEvalReport,
  ImportedTrainingRun,
  TrainingLogPoint,
} from '../types/factory';

export function parseTrainingLogFile(fileName: string, content: string): ImportedTrainingRun {
  const trimmed = content.trim();
  if (!trimmed) {
    throw new Error('Log file is empty.');
  }

  let points: TrainingLogPoint[] = [];
  let totalSteps = 0;
  let bestCheckpoint: string | undefined;

  if (trimmed.startsWith('{') || trimmed.startsWith('[')) {
    const parsed = JSON.parse(trimmed);
    const history: Array<Record<string, unknown>> = Array.isArray(parsed)
      ? parsed
      : Array.isArray(parsed.log_history)
        ? parsed.log_history
        : Array.isArray(parsed.history)
          ? parsed.history
          : [];

    if (history.length === 0) {
      throw new Error('JSON file does not contain a `log_history` or `history` array.');
    }

    const byStep = new Map<number, TrainingLogPoint>();
    for (const entry of history) {
      const step = Number(entry.step ?? entry.global_step ?? 0);
      if (!Number.isFinite(step) || step < 0) continue;
      const existing = byStep.get(step) ?? { step };
      if (entry.epoch !== undefined) existing.epoch = Number(entry.epoch);
      if (entry.loss !== undefined) existing.loss = Number(entry.loss);
      if (entry.eval_loss !== undefined) existing.evalLoss = Number(entry.eval_loss);
      if (entry.learning_rate !== undefined) existing.learningRate = Number(entry.learning_rate);
      byStep.set(step, existing);
    }

    points = Array.from(byStep.values()).sort((a, b) => a.step - b.step);
    totalSteps = Number(parsed.global_step ?? parsed.max_steps ?? points[points.length - 1]?.step ?? 0);
    if (typeof parsed.best_model_checkpoint === 'string') {
      bestCheckpoint = parsed.best_model_checkpoint;
    }
  } else {
    // Parse CSV: step,epoch,loss,eval_loss,learning_rate
    const lines = trimmed.split(/\r\n?|\n/).filter((l) => l.trim().length > 0);
    if (lines.length < 2) {
      throw new Error('CSV log needs a header row and at least one data row.');
    }
    const headers = lines[0].split(',').map((h) => h.trim().toLowerCase());
    for (const line of lines.slice(1)) {
      const cols = line.split(',').map((c) => c.trim());
      const getVal = (keys: string[]) => {
        const idx = headers.findIndex((h) => keys.includes(h));
        if (idx === -1 || !cols[idx]) return undefined;
        const n = Number(cols[idx]);
        return Number.isFinite(n) ? n : undefined;
      };
      const step = getVal(['step', 'global_step']) ?? points.length + 1;
      points.push({
        step,
        epoch: getVal(['epoch']),
        loss: getVal(['loss', 'train_loss']),
        evalLoss: getVal(['eval_loss', 'val_loss']),
        learningRate: getVal(['learning_rate', 'lr']),
      });
    }
    points.sort((a, b) => a.step - b.step);
    totalSteps = points[points.length - 1]?.step ?? points.length;
  }

  if (points.length === 0) {
    throw new Error('No numeric step entries were found in the uploaded log.');
  }

  const trainLosses = points.filter((p) => typeof p.loss === 'number');
  const evalLosses = points.filter((p) => typeof p.evalLoss === 'number');

  const finalTrainLoss = trainLosses.length > 0 ? trainLosses[trainLosses.length - 1].loss : undefined;
  const bestEvalLoss =
    evalLosses.length > 0
      ? Math.min(...evalLosses.map((p) => p.evalLoss as number))
      : undefined;

  return {
    fileName,
    importedAt: new Date().toISOString(),
    totalSteps,
    points,
    finalTrainLoss,
    bestEvalLoss,
    bestCheckpoint,
    rawSource: trimmed.slice(0, 50000),
  };
}

export function parseEvalReportFile(
  fileName: string,
  content: string,
  role: 'base' | 'existing_adapter' | 'candidate_adapter'
): ImportedEvalReport {
  const parsed = JSON.parse(content);
  const rawTasks: Array<Record<string, unknown>> = Array.isArray(parsed.tasks)
    ? parsed.tasks
    : Array.isArray(parsed.results)
      ? parsed.results
      : [];

  if (rawTasks.length === 0 && typeof parsed.total_tasks !== 'number') {
    throw new Error('Evaluation JSON must contain a `tasks` or `results` array produced by scripts/evaluate_model.py.');
  }

  const tasks: BenchmarkTaskResult[] = rawTasks.map((t, idx) => ({
    taskId: String(t.task_id ?? t.taskId ?? `task_${idx + 1}`),
    passed: Boolean(t.passed),
    errorType: (t.error_type ?? t.errorType ?? (t.passed ? 'none' : 'runtime_error')) as BenchmarkTaskResult['errorType'],
    message: t.message ? String(t.message) : undefined,
    extractedPreview: t.extracted_code ? String(t.extracted_code).slice(0, 300) : undefined,
  }));

  const errorCounts: Record<string, number> = {};
  for (const t of tasks) {
    if (!t.passed) {
      const k = t.errorType ?? 'runtime_error';
      errorCounts[k] = (errorCounts[k] ?? 0) + 1;
    }
  }

  const totalTasks = tasks.length > 0 ? tasks.length : Number(parsed.total_tasks ?? 0);
  const passedTasks = tasks.length > 0 ? tasks.filter((t) => t.passed).length : Number(parsed.passed_tasks ?? 0);
  const passAt1 = totalTasks > 0 ? (passedTasks / totalTasks) * 100 : 0;

  return {
    id: `${role}_${Date.now()}`,
    label:
      role === 'base'
        ? 'Base Model'
        : role === 'existing_adapter'
          ? 'Existing Adapter (sardhan-lora-v0)'
          : 'Candidate Adapter (new run)',
    role,
    fileName,
    importedAt: new Date().toISOString(),
    modelName: String(parsed.base_model ?? parsed.model_name ?? 'Unknown model'),
    adapterName: parsed.adapter_path ? String(parsed.adapter_path) : undefined,
    totalTasks,
    passedTasks,
    passAt1: Number(passAt1.toFixed(1)),
    errorCounts,
    tasks,
  };
}

export function triggerTextDownload(fileName: string, content: string, mime = 'text/plain;charset=utf-8') {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = fileName;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
