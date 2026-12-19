export interface ExtractionAnalysis {
  naiveCode: string;
  robustCode: string;
  extractionMethod: 'python_fence' | 'generic_fence' | 'unclosed_fence' | 'raw_fallback' | 'empty';
  warnings: string[];
}

export interface PythonSyntaxInspection {
  likelyValid: boolean;
  issues: string[];
  hasFunctionDef: boolean;
  hasReturnStatement: boolean;
  usesPrintOnly: boolean;
  usesInputCall: boolean;
  hasTodoOrPassOnly: boolean;
  lineCount: number;
}

export function extractGeneratedPython(rawOutput: string): ExtractionAnalysis {
  const warnings: string[] = [];
  if (!rawOutput || !rawOutput.trim()) {
    return {
      naiveCode: '',
      robustCode: '',
      extractionMethod: 'empty',
      warnings: ['Output is empty — check EOS token placement and max_new_tokens.'],
    };
  }

  const trimmed = rawOutput.trim();
  const naiveCode = trimmed;

  const pyFence = trimmed.match(/```(?:python|py)\s*\n([\s\S]*?)```/i);
  if (pyFence && pyFence[1].trim()) {
    const code = pyFence[1].replace(/\r\n?/g, '\n').trimEnd();
    if (!trimmed.startsWith('```')) {
      warnings.push('Leading conversational prose detected — naive eval without extraction will throw SyntaxError.');
    }
    if (!trimmed.endsWith('```')) {
      warnings.push('Trailing prose detected after closing code fence — strip it before execution.');
    }
    return {
      naiveCode,
      robustCode: code,
      extractionMethod: 'python_fence',
      warnings,
    };
  }

  const genericFence = trimmed.match(/```\s*\n([\s\S]*?)```/);
  if (genericFence && genericFence[1].trim()) {
    warnings.push('Generic markdown fence used (missing `python` tag).');
    return {
      naiveCode,
      robustCode: genericFence[1].replace(/\r\n?/g, '\n').trimEnd(),
      extractionMethod: 'generic_fence',
      warnings,
    };
  }

  const unclosedFence = trimmed.match(/```(?:python|py)?\s*\n([\s\S]*)$/i);
  if (unclosedFence && unclosedFence[1].trim()) {
    warnings.push('Unclosed code fence detected — model likely hit max_new_tokens or stopped early.');
    return {
      naiveCode,
      robustCode: unclosedFence[1].replace(/\r\n?/g, '\n').trimEnd(),
      extractionMethod: 'unclosed_fence',
      warnings,
    };
  }

  warnings.push('No markdown code fences found; falling back to raw output trimming.');
  return {
    naiveCode,
    robustCode: trimmed.replace(/\r\n?/g, '\n'),
    extractionMethod: 'raw_fallback',
    warnings,
  };
}

export function inspectPythonStructure(code: string): PythonSyntaxInspection {
  const issues: string[] = [];
  const lines = code.split('\n');

  if (!code.trim()) {
    return {
      likelyValid: false,
      issues: ['Empty Python code string.'],
      hasFunctionDef: false,
      hasReturnStatement: false,
      usesPrintOnly: false,
      usesInputCall: false,
      hasTodoOrPassOnly: false,
      lineCount: 0,
    };
  }

  // Check balanced brackets outside basic strings & comments
  const stack: string[] = [];
  const pairs: Record<string, string> = { ')': '(', ']': '[', '}': '{' };
  let inSingle = false;
  let inDouble = false;
  let escaped = false;

  for (let i = 0; i < code.length; i++) {
    const ch = code[i];
    if (ch === '\n') {
      if (inSingle || inDouble) {
        // Ignore multiline triple quotes simplistically
      }
      escaped = false;
      continue;
    }
    if (escaped) {
      escaped = false;
      continue;
    }
    if (ch === '\\') {
      escaped = true;
      continue;
    }
    if (ch === '#' && !inSingle && !inDouble) {
      while (i < code.length && code[i] !== '\n') i++;
      continue;
    }
    if (ch === "'" && !inDouble) {
      if (code.slice(i, i + 3) === "'''") {
        inSingle = !inSingle;
        i += 2;
      } else {
        inSingle = !inSingle;
      }
      continue;
    }
    if (ch === '"' && !inSingle) {
      if (code.slice(i, i + 3) === '"""') {
        inDouble = !inDouble;
        i += 2;
      } else {
        inDouble = !inDouble;
      }
      continue;
    }
    if (inSingle || inDouble) continue;

    if (ch === '(' || ch === '[' || ch === '{') {
      stack.push(ch);
    } else if (ch === ')' || ch === ']' || ch === '}') {
      const top = stack.pop();
      if (top !== pairs[ch]) {
        issues.push(`Unmatched bracket '${ch}' detected (check truncation or syntax).`);
        break;
      }
    }
  }

  if (stack.length > 0) {
    issues.push(`Unclosed delimiter(s): ${stack.join(' ')} (possible token truncation).`);
  }

  if (/```/.test(code)) {
    issues.push('Raw markdown fence ``` remains inside code — extractor failed.');
  }

  // Check block statements missing trailing colon
  lines.forEach((line, idx) => {
    const stripped = line.replace(/#.*$/, '').trim();
    if (!stripped) return;
    if (/^(def|class|if|elif|else|for|while|try|except|finally|with)\b/.test(stripped)) {
      if (!stripped.endsWith(':') && !stripped.endsWith('\\') && !stripped.includes('(')) {
        issues.push(`Line ${idx + 1}: block statement may be missing ':'.`);
      } else if (/^def\s+\w+\([^)]*\)\s*(->\s*[^:]+)?$/.test(stripped)) {
        issues.push(`Line ${idx + 1}: function definition is missing ':'.`);
      }
    }
    if (/^print\s+['"]/.test(stripped)) {
      issues.push(`Line ${idx + 1}: Python 2 print statement detected (missing parentheses).`);
    }
    if (/\t/.test(line) && /^ +/.test(line)) {
      issues.push(`Line ${idx + 1}: mixed tabs and spaces (TabError in Python 3).`);
    }
  });

  const hasFunctionDef = /^\s*def\s+[a-zA-Z_]\w*\s*\(/m.test(code);
  const hasReturnStatement = /^\s*return\b/m.test(code);
  const usesPrint = /\bprint\s*\(/.test(code);
  const usesPrintOnly = usesPrint && !hasReturnStatement;
  const usesInputCall = /\binput\s*\(/.test(code);
  const hasTodoOrPassOnly = /^\s*(pass|raise\s+NotImplementedError)\b/m.test(code) && !hasReturnStatement;

  if (usesInputCall) {
    issues.push('Contains input() call — unit test harness will hang or timeout.');
  }
  if (usesPrintOnly && hasFunctionDef) {
    issues.push('Function prints instead of returning a value — unit test assertions will receive None.');
  }
  if (hasTodoOrPassOnly) {
    issues.push('Function body looks like a placeholder (pass / NotImplementedError).');
  }
  if (!hasFunctionDef) {
    issues.push('No `def function_name(...)` found — unit tests importing an entry_point will fail.');
  }

  return {
    likelyValid: issues.length === 0,
    issues,
    hasFunctionDef,
    hasReturnStatement,
    usesPrintOnly,
    usesInputCall,
    hasTodoOrPassOnly,
    lineCount: lines.length,
  };
}

export function buildQwenChatMLPrompt(systemPrompt: string, userPrompt: string): string {
  return [
    `<|im_start|>system`,
    systemPrompt.trim(),
    `<|im_end|>`,
    `<|im_start|>user`,
    userPrompt.trim(),
    `<|im_end|>`,
    `<|im_start|>assistant`,
    ``,
  ].join('\n');
}

export function estimateLoraVramGb(opts: {
  paramsB: number;
  quantization: 'none_fp16' | 'none_bf16' | '4bit_nf4';
  batchSize: number;
  maxSeqLength: number;
  rank: number;
  gradientCheckpointing: boolean;
}) {
  const baseWeightGb = opts.quantization === '4bit_nf4' ? opts.paramsB * 0.65 : opts.paramsB * 2.05;
  const loraParamsM = opts.paramsB * 18 * (opts.rank / 16); // approximate projection adapter size
  const adapterAndOptimGb = (loraParamsM * 16) / 1024; // AdamW fp32 states + grads
  const seqFactor = opts.maxSeqLength / 1024;
  const activationRaw = opts.batchSize * seqFactor * (opts.paramsB * 2.4 + 0.8);
  const activationGb = opts.gradientCheckpointing ? activationRaw * 0.42 : activationRaw;
  const cudaOverheadGb = 0.9;
  const totalGb = baseWeightGb + adapterAndOptimGb + activationGb + cudaOverheadGb;

  return {
    baseWeightGb: Number(baseWeightGb.toFixed(2)),
    adapterAndOptimGb: Number(adapterAndOptimGb.toFixed(2)),
    activationGb: Number(activationGb.toFixed(2)),
    cudaOverheadGb,
    totalGb: Number(totalGb.toFixed(2)),
    fitsT4: totalGb <= 14.5,
  };
}
