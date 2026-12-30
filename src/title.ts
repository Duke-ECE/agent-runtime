import { normalizeContext } from "@earendil-works/pi-ai";
import { createModel, createStreamFn, type SessionLlmConfig } from "./llm.js";

/**
 * One-shot session title generation. Called with the session's own LLM config
 * and the first user message; resolves to the raw (unsanitized) title text.
 * This is the injectable seam: tests replace it via createRuntime options.
 */
export type TitleGenerator = (llm: SessionLlmConfig, firstUserMessage: string) => Promise<string>;

const TITLE_SYSTEM_PROMPT =
  "You write very short conversation titles. Title this conversation in at most 8 words, " +
  "no quotes, no punctuation at the end. Reply with the title only.";

/** Titles are cosmetic; keep the completion small. Not tiny on purpose:
 *  reasoning models (e.g. OpenRouter's gpt-oss) burn a few hundred tokens
 *  thinking before the first content token — a small budget starves them
 *  into an empty finish_reason=length completion. */
const TITLE_MAX_TOKENS = 1024;
const TITLE_MAX_CHARS = 80;

/**
 * Normalize a raw LLM title: keep the first line, trim, strip surrounding
 * quotes, cap at ~80 chars. Returns "" when nothing usable remains.
 */
export function sanitizeTitle(raw: string): string {
  const firstLine = (raw.split("\n", 1)[0] ?? "").trim();
  const unquoted = firstLine.replace(/^["'“”‘’]+|["'“”‘’]+$/g, "").trim();
  return unquoted.slice(0, TITLE_MAX_CHARS).trimEnd();
}

/**
 * Default title generator: a single direct model stream (no Agent run) seeded
 * with the user's first message, using the session's own model and endpoint.
 */
export const generateTitle: TitleGenerator = async (llm, firstUserMessage) => {
  const stream = await createStreamFn(llm)(
    createModel(llm),
    normalizeContext({
      systemPrompt: TITLE_SYSTEM_PROMPT,
      messages: [{ role: "user", content: firstUserMessage, timestamp: Date.now() }],
    }),
    { maxTokens: TITLE_MAX_TOKENS },
  );
  const message = await stream.result();
  if (message.stopReason === "error" || message.stopReason === "aborted") {
    throw new Error(message.errorMessage ?? "title generation failed");
  }
  const text = message.content
    .filter((part): part is { type: "text"; text: string } => part.type === "text")
    .map((part) => part.text)
    .join("");
  // Surface starved completions (e.g. reasoning models hitting the token
  // budget before any content) instead of silently skipping the title.
  if (!text.trim()) {
    throw new Error(`title generation returned empty text (stopReason=${message.stopReason})`);
  }
  return text;
};


// Resolve on each attempt so a removed provider is not reused, including
// after a delayed retry. Lookup failures fall back to the chat model.
export async function resolveTitleProvider(url?: string, token?: string): Promise<SessionLlmConfig | undefined> {
  if (!url || !token) return undefined;
  try {
    const response = await fetch(url, {
      headers: { Authorization: `Bearer ${token}` },
      redirect: "error",
      cache: "no-store",
      signal: AbortSignal.timeout(5_000),
    });
    if (response.status === 204) return undefined;
    if (!response.ok) {
      console.warn(`title provider lookup returned HTTP ${response.status}`);
      return undefined;
    }
    const config = await response.json() as { api_key?: string; base_url?: string; model?: string } | null;
    if (config && typeof config.api_key === "string" && config.api_key
      && typeof config.base_url === "string" && config.base_url
      && typeof config.model === "string" && config.model) {
      return { apiKey: config.api_key, baseUrl: config.base_url, model: config.model };
    }
  } catch {
    console.warn("title provider lookup failed");
  }
  return undefined;
}
