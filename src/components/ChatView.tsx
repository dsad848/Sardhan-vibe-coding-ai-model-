import { useState } from 'react';
import { Send, Copy, Check } from 'lucide-react';
import { buildQwenChatMLPrompt } from '../lib/diagnosticEngine';
import { estimateTokens } from '../lib/datasetEngine';
import { FactoryState } from '../types/factory';

interface ChatViewProps {
  state: FactoryState;
  onUpdateEndpoint: (url: string) => void;
}

interface ChatMessage {
  role: 'user' | 'assistant' | 'error';
  content: string;
}

export function ChatView({ state, onUpdateEndpoint }: ChatViewProps) {
  const [mode, setMode] = useState<'offline' | 'endpoint'>('offline');
  const [prompt, setPrompt] = useState('Write a Python function `is_anagram(a: str, b: str) -> bool` ignoring spaces and case.');
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [sending, setSending] = useState(false);
  const [copied, setCopied] = useState(false);

  const formattedChatML = buildQwenChatMLPrompt(state.datasetOptions.systemPrompt, prompt);
  const estTokens = estimateTokens(formattedChatML);

  const handleCopyPrompt = async () => {
    await navigator.clipboard.writeText(formattedChatML);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  const handleSendToEndpoint = async () => {
    const trimmedUrl = state.realEndpointUrl.trim().replace(/\/+$/, '');
    if (!trimmedUrl) {
      setMessages((prev) => [
        ...prev,
        {
          role: 'error',
          content:
            'Enter a real running Gradio or OpenAI-compatible HTTP endpoint URL first (for example, your own Hugging Face Space running app.py).',
        },
      ]);
      return;
    }

    const userText = prompt.trim();
    if (!userText) return;
    setMessages((prev) => [...prev, { role: 'user', content: userText }]);
    setSending(true);
    try {
      const res = await fetch(`${trimmedUrl}/api/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ data: [userText, [], 384, 0.0] }),
      });
      if (!res.ok) {
        throw new Error(`Endpoint returned HTTP ${res.status}`);
      }
      const json = await res.json();
      const reply = Array.isArray(json.data) ? String(json.data[0]) : JSON.stringify(json);
      setMessages((prev) => [...prev, { role: 'assistant', content: reply }]);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          role: 'error',
          content: `Could not reach endpoint (${(err as Error).message}). Verify the Space is awake, public, and allows CORS requests, or open the Space URL directly in a new tab.`,
        },
      ]);
    } finally {
      setSending(false);
    }
  };

  return (
    <div className="space-y-8">
      <header className="space-y-2 border-b border-border-hairline pb-6 max-w-2xl">
        <p className="text-xs font-medium text-ink-muted">
          Honest coding chat interface · Zero paid APIs · Zero simulated replies
        </p>
        <h1 className="text-2xl sm:text-3xl font-semibold tracking-tight text-ink">
          Test Sardhan AI
        </h1>
        <p className="text-sm leading-relaxed text-ink-secondary">
          This workbench never calls paid APIs or fakes model responses. Format exact Qwen2.5
          ChatML prompts offline, or connect directly to your own running Gradio Space built from
          the exported <code className="font-mono text-xs bg-surface-subtle px-1 py-0.5 rounded">app.py</code>.
        </p>
      </header>

      <div className="flex items-center gap-1 p-1 bg-canvas border border-border-hairline rounded-lg w-fit">
        <button
          type="button"
          onClick={() => setMode('offline')}
          className={`min-h-[40px] px-4 py-1.5 rounded-md text-xs font-medium transition-colors whitespace-nowrap cursor-pointer ${
            mode === 'offline'
              ? 'bg-surface text-ink shadow-sm border border-border-hairline'
              : 'text-ink-secondary hover:text-ink'
          }`}
        >
          Offline ChatML Formatter
        </button>
        <button
          type="button"
          onClick={() => setMode('endpoint')}
          className={`min-h-[40px] px-4 py-1.5 rounded-md text-xs font-medium transition-colors whitespace-nowrap cursor-pointer ${
            mode === 'endpoint'
              ? 'bg-surface text-ink shadow-sm border border-border-hairline'
              : 'text-ink-secondary hover:text-ink'
          }`}
        >
          Connect Real Gradio Endpoint
        </button>
      </div>

      {mode === 'offline' ? (
        <section className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className="bg-surface border border-border-hairline rounded-xl p-5 space-y-3">
            <label htmlFor="chat-offline-prompt" className="block text-sm font-semibold text-ink">
              Coding prompt
            </label>
            <textarea
              id="chat-offline-prompt"
              rows={7}
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              className="w-full rounded-lg border border-border-hairline p-3 text-sm text-ink leading-relaxed resize-y"
              placeholder="Ask Sardhan AI to write or debug Python code..."
            />
            <div className="text-xs text-ink-muted tabular-nums">
              Estimated prompt tokens: ~{estTokens} · Base model: {state.baseModelId}
            </div>
          </div>

          <div className="bg-surface border border-border-hairline rounded-xl p-5 space-y-3">
            <div className="flex items-center justify-between gap-2">
              <span className="text-sm font-semibold text-ink">Exact ChatML payload</span>
              <button
                type="button"
                onClick={handleCopyPrompt}
                className="min-h-[38px] inline-flex items-center gap-1.5 px-3 py-1 rounded-lg border border-border-hairline text-xs font-medium text-ink hover:bg-surface-subtle cursor-pointer"
              >
                {copied ? <Check className="w-3.5 h-3.5 text-ok" /> : <Copy className="w-3.5 h-3.5" />}
                {copied ? 'Copied' : 'Copy prompt'}
              </button>
            </div>
            <pre className="rounded-lg bg-code-bg text-code-ink font-mono text-xs leading-relaxed p-4 overflow-auto min-h-[180px] whitespace-pre-wrap">
              {formattedChatML}
            </pre>
            <p className="text-xs text-ink-muted">
              Deploy <code className="font-mono">app.py</code> to a free Hugging Face CPU Space to
              run real mobile browser inference with zero paid API keys.
            </p>
          </div>
        </section>
      ) : (
        <section className="bg-surface border border-border-hairline rounded-xl p-5 sm:p-6 space-y-5">
          <div className="space-y-2">
            <label htmlFor="endpoint-url" className="block text-xs font-medium text-ink">
              Running Gradio Space URL (e.g. https://your-name-sardhan-ai.hf.space)
            </label>
            <input
              id="endpoint-url"
              type="url"
              value={state.realEndpointUrl}
              onChange={(e) => onUpdateEndpoint(e.target.value)}
              placeholder="https://your-name-sardhan-ai.hf.space"
              className="w-full min-h-[44px] rounded-lg border border-border-hairline px-3 text-sm font-mono text-ink"
            />
          </div>

          <div className="min-h-[180px] max-h-[360px] overflow-y-auto rounded-lg bg-canvas border border-border-hairline p-4 space-y-3">
            {messages.length === 0 ? (
              <div className="text-sm text-ink-muted text-center py-10">
                No messages sent yet. Requests go directly from your browser to the URL above.
              </div>
            ) : (
              messages.map((m, idx) => (
                <div
                  key={idx}
                  className={`rounded-lg p-3 text-sm whitespace-pre-wrap ${
                    m.role === 'user'
                      ? 'bg-accent text-white ml-8'
                      : m.role === 'error'
                        ? 'bg-danger-soft border border-red-200 text-danger mr-4'
                        : 'bg-surface border border-border-hairline text-ink font-mono text-xs mr-4'
                  }`}
                >
                  {m.content}
                </div>
              ))
            )}
          </div>

          <div className="flex flex-col sm:flex-row gap-3">
            <input
              type="text"
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault();
                  handleSendToEndpoint();
                }
              }}
              placeholder="Send a coding prompt to your running Gradio Space..."
              className="flex-1 min-h-[44px] rounded-lg border border-border-hairline px-3 text-sm text-ink"
            />
            <button
              type="button"
              onClick={handleSendToEndpoint}
              disabled={sending}
              className="min-h-[44px] inline-flex items-center justify-center gap-2 px-5 py-2 rounded-lg bg-accent text-white text-sm font-medium hover:bg-accent-hover cursor-pointer disabled:opacity-60 whitespace-nowrap"
            >
              <Send className="w-4 h-4" />
              {sending ? 'Sending...' : 'Send prompt'}
            </button>
          </div>
        </section>
      )}
    </div>
  );
}
