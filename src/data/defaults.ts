import {
  BaseModelOption,
  ComputeProvider,
  DiagnosticCheckItem,
  FactoryState,
} from '../types/factory';

export const BASE_MODELS: BaseModelOption[] = [
  {
    id: 'Qwen/Qwen2.5-Coder-0.5B-Instruct',
    label: 'Qwen2.5-Coder-0.5B-Instruct',
    paramsB: 0.49,
    license: 'Apache-2.0',
    licenseOk: true,
    contextLength: 32768,
    chatTemplate: 'chatml',
    fp16WeightsGb: 1.0,
    qlora4BitGb: 0.45,
    notes: 'Primary initial model. Fast LoRA convergence on free T4/P100 GPUs and compact enough for free CPU inference demos.',
    recommended: true,
  },
  {
    id: 'Qwen/Qwen2.5-Coder-1.5B-Instruct',
    label: 'Qwen2.5-Coder-1.5B-Instruct',
    paramsB: 1.54,
    license: 'Apache-2.0',
    licenseOk: true,
    contextLength: 32768,
    chatTemplate: 'chatml',
    fp16WeightsGb: 3.1,
    qlora4BitGb: 1.15,
    notes: 'Optional upgrade path after 0.5B diagnostic and eval baseline are verified. Needs more VRAM for batching.',
    recommended: false,
  },
  {
    id: 'deepseek-ai/deepseek-coder-1.3b-instruct',
    label: 'DeepSeek-Coder-1.3B-Instruct',
    paramsB: 1.3,
    license: 'DeepSeek Model License',
    licenseOk: true,
    contextLength: 16384,
    chatTemplate: 'deepseek',
    fp16WeightsGb: 2.6,
    qlora4BitGb: 0.95,
    notes: 'Alternative coding model. Uses a different prompt template than Qwen ChatML — verify license terms before redistribution.',
    recommended: false,
  },
  {
    id: 'bigcode/starcoder2-3b',
    label: 'StarCoder2-3B (Base)',
    paramsB: 3.0,
    license: 'BigCode OpenRAIL-M',
    licenseOk: true,
    contextLength: 16384,
    chatTemplate: 'starcoder',
    fp16WeightsGb: 6.0,
    qlora4BitGb: 2.1,
    notes: 'Base completion model (not instruction-tuned). Requires more data and careful prompt formatting; tighter on free GPUs.',
    recommended: false,
  },
];

export const COMPUTE_PROVIDERS: ComputeProvider[] = [
  {
    id: 'kaggle_free',
    name: 'Kaggle Notebooks (Free Tier)',
    category: 'free_gpu',
    gpuSpec: 'NVIDIA T4 x2 (16 GB each) or P100 (16 GB)',
    memorySpec: '16 GB VRAM · ~30 GB host RAM',
    quotaSpec: 'Up to ~30 GPU hrs/week (subject to Kaggle policy)',
    sessionLimit: 'Up to 12 hours per interactive/save session',
    trainingSuitable: 'yes',
    inferenceSuitable: 'yes',
    androidBrowserUsable: 'Usable via Chrome Desktop Mode or Kaggle CLI in Termux',
    accountRequirements: 'Free Kaggle account + phone verification for GPU & internet toggle',
    caveats: 'Verify your remaining weekly quota in Kaggle Account Settings before running. No paid card required.',
    verifiedUrl: 'https://www.kaggle.com/code',
  },
  {
    id: 'hf_zerogpu',
    name: 'Hugging Face Spaces (ZeroGPU)',
    category: 'zero_gpu',
    gpuSpec: 'Dynamic shared H200/A100 slice via @spaces.GPU',
    memorySpec: 'Shared pool · short per-call execution window',
    quotaSpec: 'Short daily runtime quota (tighter for free accounts)',
    sessionLimit: '60s–120s typical per decorated function call',
    trainingSuitable: 'no',
    inferenceSuitable: 'yes',
    androidBrowserUsable: 'Excellent — Gradio UI works cleanly on Android phones',
    accountRequirements: 'Free Hugging Face account (note: hosting ZeroGPU Spaces often requires HF PRO or org grant)',
    caveats: 'NOT suitable for arbitrary long-running LoRA training loops. Use only for Gradio inference demos and short unit checks.',
    verifiedUrl: 'https://huggingface.co/zero-gpu-explorers',
  },
  {
    id: 'hf_cpu_basic',
    name: 'Hugging Face Spaces (Free CPU Basic)',
    category: 'free_cpu',
    gpuSpec: 'No GPU (CPU only)',
    memorySpec: '2 vCPU · 16 GB RAM · 50 GB ephemeral disk',
    quotaSpec: 'Always free tier (sleeps after inactivity)',
    sessionLimit: 'Sleeps after ~48h idle; restarts cleanly',
    trainingSuitable: 'no',
    inferenceSuitable: 'limited',
    androidBrowserUsable: 'Excellent — ideal for hosting your Sardhan Gradio chat UI',
    accountRequirements: 'Free Hugging Face account (no card required)',
    caveats: 'Slow for generation (~3–10 tok/s for 0.5B FP32/INT8) and unsuitable for multi-epoch training. Good for dataset scripts & chat test.',
    verifiedUrl: 'https://huggingface.co/docs/hub/spaces-overview',
  },
  {
    id: 'lightning_free',
    name: 'Lightning AI Studio (Free Tier)',
    category: 'free_gpu',
    gpuSpec: 'CPU studio + limited free monthly GPU credits',
    memorySpec: 'Varies by active GPU SKU (check studio picker)',
    quotaSpec: 'Monthly free credit allowance (verify current balance)',
    sessionLimit: 'Auto-sleeps when idle to protect free allowance',
    trainingSuitable: 'limited',
    inferenceSuitable: 'yes',
    androidBrowserUsable: 'Best in Chrome Desktop Mode or tablet; Termux SSH works',
    accountRequirements: 'Free account + phone verification; check credit meter first',
    caveats: 'Do NOT attach a paid payment method. Stop immediately if free credits drop to zero.',
    verifiedUrl: 'https://lightning.ai',
  },
  {
    id: 'android_termux',
    name: 'Local Android (Termux CPU)',
    category: 'local',
    gpuSpec: 'Phone ARM CPU only (no CUDA)',
    memorySpec: 'Typically 4–12 GB shared RAM',
    quotaSpec: 'Unlimited offline · battery & thermal limited',
    sessionLimit: 'Android may kill background processes',
    trainingSuitable: 'no',
    inferenceSuitable: 'limited',
    androidBrowserUsable: 'Native app (install from F-Droid, not Play Store)',
    accountRequirements: 'None (100% local open source)',
    caveats: 'Ideal for Git versioning, running prepare_dataset.py, pytest unit tests, and benchmark diagnostics. Not for PyTorch CUDA LoRA training.',
    verifiedUrl: 'https://termux.dev',
  },
];

export const DEFAULT_SYSTEM_PROMPT =
  'You are Sardhan AI, an accurate Python coding assistant. Return clean, runnable Python code inside a single ```python code block with no extra explanation unless asked.';

export const DEFAULT_DIAGNOSTIC_CHECKS: DiagnosticCheckItem[] = [
  {
    id: 'dataset_format',
    title: 'Dataset quality & formatting',
    summary: 'Inspect JSONL integrity, empty targets, ChatML tags, trailing EOS tokens, and duplicate prompts.',
    status: 'pending',
    findings: '',
    rootCauseHint: 'Missing `<|im_end|>` EOS tokens or empty/prose-only outputs cause runaway generations that break eval parsers.',
    remediation: 'Normalize every row to strict ChatML `messages` format and drop stub (`TODO`/`pass`) or duplicate examples.',
  },
  {
    id: 'prompt_construction',
    title: 'Prompt construction',
    summary: 'Verify eval script calls `tokenizer.apply_chat_template(..., add_generation_prompt=True)` matching training.',
    status: 'pending',
    findings: '',
    rootCauseHint: 'Feeding raw docstrings or Alpaca text directly to Qwen2.5-Coder-0.5B-Instruct skips `<|im_start|>assistant` markers and triggers rambling text.',
    remediation: 'Use identical `system` prompt and `apply_chat_template` settings in both `train_lora.py` and `evaluate_model.py`.',
  },
  {
    id: 'code_extraction',
    title: 'Generated-code extraction',
    summary: 'Check whether markdown fences, leading commentary, or indented snippets break extraction before execution.',
    status: 'pending',
    findings: '',
    rootCauseHint: 'Executing raw model output containing prose or ```python fences raises immediate SyntaxError and forces 0% pass rate even for correct code.',
    remediation: 'Extract fenced ```python blocks first, fall back to stripped raw code, and trim trailing prose safely before `ast.parse()`.',
  },
  {
    id: 'syntax_runtime',
    title: 'Python syntax & runtime checks',
    summary: 'Inspect extracted completions with `ast.parse()` and capture exact exception classes (SyntaxError, IndentationError, NameError).',
    status: 'pending',
    findings: '',
    rootCauseHint: 'Missing function header (`def ...`), truncated `max_new_tokens`, or missing imports cause silent 0% benchmark failures.',
    remediation: 'Keep `max_new_tokens >= 256`, preserve imports, and log the exact traceback per failed task instead of collapsing all failures into 0%.',
  },
  {
    id: 'unit_test_harness',
    title: 'Unit-test harness integrity',
    summary: 'Confirm test assertions match exact function names, parameter order, return values vs print(), and timeout settings.',
    status: 'pending',
    findings: '',
    rootCauseHint: 'A single mismatch (e.g. calling `solve()` when the prompt asked for `two_sum()`, or printing instead of returning) scores both base and adapter at 0%.',
    remediation: 'Run a known-good reference solution through the exact same harness first; the reference must score 100% before benchmarking any model.',
  },
  {
    id: 'model_adapter_loading',
    title: 'Model loading & adapter compatibility',
    summary: 'Verify `base_model_name_or_path`, `pad_token_id`, `eos_token_id`, `target_modules`, dtype (`float16` vs `bfloat16`), and LoRA merge flag.',
    status: 'pending',
    findings: '',
    rootCauseHint: 'Setting `pad_token == eos_token` carelessly masks EOS loss; using `bfloat16` on T4 GPUs or forgetting `model.eval()` degrades output quality severely.',
    remediation: 'Log trainable/loaded adapter weights norm, verify `tokenizer.eos_token_id` stops generation, and compare `fp16` on T4 vs `bf16` on Ampere+.',
  },
];

export const DEFAULT_SAMPLE_PROMPT = `Write a Python function \`is_palindrome(text: str) -> bool\` that ignores case and non-alphanumeric characters.`;

export const DEFAULT_SAMPLE_OUTPUT = `Sure! Here is a clean Python solution:

\`\`\`python
def is_palindrome(text: str) -> bool:
    cleaned = "".join(ch.lower() for ch in text if ch.isalnum())
    return cleaned == cleaned[::-1]
\`\`\`

Let me know if you want unit tests as well!`;

export const DEFAULT_EVAL_TASKS_JSONL = [
  {
    task_id: 'py_01_palindrome',
    prompt: 'Write a Python function `is_palindrome(text: str) -> bool` that returns True if text is a palindrome ignoring case and non-alphanumeric characters.',
    entry_point: 'is_palindrome',
    canonical_solution: 'def is_palindrome(text: str) -> bool:\n    cleaned = "".join(c.lower() for c in text if c.isalnum())\n    return cleaned == cleaned[::-1]\n',
    tests: 'assert is_palindrome("A man, a plan, a canal: Panama") is True\nassert is_palindrome("race a car") is False\nassert is_palindrome("") is True\nassert is_palindrome("12321") is True',
  },
  {
    task_id: 'py_02_two_sum',
    prompt: 'Write a Python function `two_sum(nums: list[int], target: int) -> list[int]` that returns the two indices whose values sum to target.',
    entry_point: 'two_sum',
    canonical_solution: 'def two_sum(nums: list[int], target: int) -> list[int]:\n    seen = {}\n    for idx, val in enumerate(nums):\n        need = target - val\n        if need in seen:\n            return [seen[need], idx]\n        seen[val] = idx\n    return []\n',
    tests: 'assert two_sum([2, 7, 11, 15], 9) == [0, 1]\nassert two_sum([3, 2, 4], 6) == [1, 2]\nassert two_sum([3, 3], 6) == [0, 1]',
  },
  {
    task_id: 'py_03_fizzbuzz',
    prompt: 'Write a Python function `fizzbuzz(n: int) -> list[str]` returning strings from 1 to n with Fizz for multiples of 3, Buzz for 5, and FizzBuzz for both.',
    entry_point: 'fizzbuzz',
    canonical_solution: 'def fizzbuzz(n: int) -> list[str]:\n    out = []\n    for i in range(1, n + 1):\n        if i % 15 == 0:\n            out.append("FizzBuzz")\n        elif i % 3 == 0:\n            out.append("Fizz")\n        elif i % 5 == 0:\n            out.append("Buzz")\n        else:\n            out.append(str(i))\n    return out\n',
    tests: 'assert fizzbuzz(5) == ["1", "2", "Fizz", "4", "Buzz"]\nassert fizzbuzz(15)[-1] == "FizzBuzz"\nassert fizzbuzz(0) == []',
  },
  {
    task_id: 'py_04_flatten',
    prompt: 'Write a Python function `flatten_once(items: list) -> list` that flattens one level of nested lists while preserving non-list items.',
    entry_point: 'flatten_once',
    canonical_solution: 'def flatten_once(items: list) -> list:\n    result = []\n    for item in items:\n        if isinstance(item, list):\n            result.extend(item)\n        else:\n            result.append(item)\n    return result\n',
    tests: 'assert flatten_once([[1, 2], [3], 4]) == [1, 2, 3, 4]\nassert flatten_once([[], [1, [2]]]) == [1, [2]]\nassert flatten_once([]) == []',
  },
  {
    task_id: 'py_05_word_freq',
    prompt: 'Write a Python function `word_frequency(text: str) -> dict[str, int]` that counts lowercase alphanumeric words separated by whitespace or punctuation.',
    entry_point: 'word_frequency',
    canonical_solution: 'import re\ndef word_frequency(text: str) -> dict[str, int]:\n    counts = {}\n    for w in re.findall(r"[a-z0-9]+", text.lower()):\n        counts[w] = counts.get(w, 0) + 1\n    return counts\n',
    tests: 'assert word_frequency("Code, code! Test.") == {"code": 2, "test": 1}\nassert word_frequency("") == {}',
  },
  {
    task_id: 'py_06_safe_divide',
    prompt: 'Write a Python function `safe_divide(a: float, b: float, default=None)` that returns a / b, or default when b == 0.',
    entry_point: 'safe_divide',
    canonical_solution: 'def safe_divide(a: float, b: float, default=None):\n    if b == 0:\n        return default\n    return a / b\n',
    tests: 'assert safe_divide(10, 2) == 5.0\nassert safe_divide(10, 0) is None\nassert safe_divide(10, 0, -1) == -1',
  },
];

export const SAMPLE_FIXTURE_JSONL = JSON.stringify(
  {
    instruction: 'Write a Python function `reverse_words(s: str) -> str` that reverses the order of words.',
    input: '',
    output: '```python\ndef reverse_words(s: str) -> str:\n    return " ".join(s.split()[::-1])\n```',
  }
) + '\n' + [
  {
    instruction: 'Write a Python function `reverse_words(s: str) -> str` that reverses the order of words.',
    input: '',
    output: '```python\ndef reverse_words(s: str) -> str:\n    return " ".join(s.split()[::-1])\n```',
  },
  {
    prompt: 'Write a Python function `clamp(value: float, low: float, high: float) -> float`.',
    completion: '```python\ndef clamp(value: float, low: float, high: float) -> float:\n    return max(low, min(value, high))\n```',
  },
  {
    messages: [
      { role: 'system', content: DEFAULT_SYSTEM_PROMPT },
      { role: 'user', content: 'Write a Python function `unique_preserve_order(items: list) -> list`.' },
      { role: 'assistant', content: '```python\ndef unique_preserve_order(items: list) -> list:\n    return list(dict.fromkeys(items))\n```' },
    ],
  },
  {
    instruction: 'Implement binary search in Python returning the index or -1.',
    input: '',
    output: '```python\ndef binary_search(arr: list[int], target: int) -> int:\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n```',
  },
  {
    instruction: 'Write a broken stub to test cleaning filter.',
    input: '',
    output: 'TODO: implement later',
  },
  {
    instruction: 'Write a Python function `chunk_list(items: list, size: int) -> list[list]`.',
    input: 'Raise ValueError if size <= 0.',
    output: '```python\ndef chunk_list(items: list, size: int) -> list[list]:\n    if size <= 0:\n        raise ValueError("size must be positive")\n    return [items[i:i + size] for i in range(0, len(items), size)]\n```',
  },
  {
    instruction: 'Write a Python function `is_even(n: int) -> bool`.',
    input: '',
    output: '```python\ndef is_even(n: int) -> bool:\n    return n % 2 == 0\n```',
  },
].map((row) => JSON.stringify(row)).join('\n');

export function createInitialFactoryState(): FactoryState {
  const computeChecklists: FactoryState['computeChecklists'] = {};
  for (const p of COMPUTE_PROVIDERS) {
    computeChecklists[p.id] = {
      providerId: p.id,
      accountCreated: false,
      phoneOrIdVerified: false,
      noBillingCardAttached: true,
      quotaChecked: false,
      selectedForTraining: false,
      notes: '',
    };
  }

  return {
    baseModelId: 'Qwen/Qwen2.5-Coder-0.5B-Instruct',
    protectedAdapter: {
      name: 'sardhan-lora-v0',
      pathOrRepo: 'artifacts/sardhan-lora-v0-protected',
      locked: true,
      notes: 'Existing Sardhan LoRA adapter preserved strictly read-only. Generated scripts refuse to overwrite this path.',
    },
    candidateAdapterName: 'sardhan-lora-v1',
    diagnosticChecks: DEFAULT_DIAGNOSTIC_CHECKS.map((item) => ({ ...item })),
    importedDiagnosticReport: null,
    diagnosticSampleInput: '',
    diagnosticSamplePrompt: DEFAULT_SAMPLE_PROMPT,
    diagnosticSampleOutput: DEFAULT_SAMPLE_OUTPUT,
    datasetOptions: {
      stripEmpty: true,
      normalizeLineEndings: true,
      deduplicateExact: true,
      deduplicateNormalized: true,
      removeStubOutputs: true,
      requireCodeFenceOrDef: true,
      minOutputChars: 16,
      maxTotalChars: 12000,
      systemPrompt: DEFAULT_SYSTEM_PROMPT,
      trainRatio: 0.9,
      seed: 42,
    },
    computeChecklists,
    verifiedComputeReport: null,
    loraConfig: {
      rank: 16,
      alpha: 32,
      dropout: 0.05,
      targetModules: ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
      quantization: 'none_fp16',
      learningRate: 2e-4,
      batchSize: 2,
      gradAccumSteps: 8,
      epochs: 2,
      maxSeqLength: 1024,
      lrScheduler: 'cosine',
      warmupRatio: 0.05,
      weightDecay: 0.01,
      saveSteps: 50,
      evalSteps: 50,
      loggingSteps: 10,
      saveTotalLimit: 3,
      resumeFromCheckpoint: true,
      seed: 42,
      candidateAdapterName: 'sardhan-lora-v1',
      outputDir: 'artifacts/sardhan-lora-v1',
      datasetRepoOrPath: 'data/processed',
      datasetVersion: 'dataset-v1.0.0',
      useGradientCheckpointing: true,
    },
    importedTrainingRun: null,
    importedEvalReports: {
      base: null,
      existing_adapter: null,
      candidate_adapter: null,
    },
    publishApproval: {
      diagnosticCompleted: false,
      realEvalVerified: false,
      existingAdapterUntouched: true,
      licenseAttributionChecked: false,
      privateRepoDefault: true,
      explicitOverwriteConfirmed: false,
      targetRepoId: '',
      exportFormat: 'adapter_only',
    },
    realEndpointUrl: '',
    savedAt: new Date().toISOString(),
  };
}

export function getBaseModel(id: string): BaseModelOption {
  return BASE_MODELS.find((m) => m.id === id) ?? BASE_MODELS[0];
}
