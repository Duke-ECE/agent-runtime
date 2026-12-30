import type { Agent } from "@earendil-works/pi-agent-core";
import type { SessionLlmConfig } from "./llm.js";
import type { ProjectAttachment } from "./project-attachments.js";
import type { TurnMessageInput } from "./session-client.js";
import { toolDefinitionsJson } from "./tool-definitions.js";
import { INSTRUCTION_PATH, type WorkspaceInstructions } from "./workspace-instructions.js";

/** Markers seeded from previously saved transcript metadata. */
export interface TurnMarkers {
  lastRecordedSystemPrompt?: string;
  lastRecordedLlm?: string;
  lastRecordedInstructionsDigest?: string;
  lastRecordedTools?: string;
}

interface TurnState extends TurnMarkers {
  agent: Agent;
  llm: SessionLlmConfig;
  systemPrompt: string;
  instructions?: WorkspaceInstructions;
}

interface CompletedTurn {
  startedAt: Date;
  content: string;
  attachments?: ProjectAttachment[];
  assistantText: string;
  inputTokens: number;
  outputTokens: number;
  toolMessages: TurnMessageInput[];
  supportsWorkspaceRead: boolean;
}

export function buildTurnTranscript(
  state: TurnState,
  { startedAt, content, attachments, assistantText, inputTokens, outputTokens, toolMessages, supportsWorkspaceRead }: CompletedTurn,
): { turn: TurnMessageInput[]; markers: TurnMarkers } {
  const now = new Date();
  const turn: TurnMessageInput[] = [];
  const markers: TurnMarkers = {};
  // Persist the session's current system prompt as a transcript
  // "system" message whenever it differs from the last one recorded
  // (first turn of a fresh session, or a changed prompt after a
  // resume). The runtime records markers after the append is acknowledged.
  if (state.systemPrompt && state.systemPrompt !== state.lastRecordedSystemPrompt) {
    turn.push({
      role: "system",
      contentJson: JSON.stringify({ content: state.systemPrompt }),
      createdAt: startedAt,
    });
    markers.lastRecordedSystemPrompt = state.systemPrompt;
  }
  // Record the model-facing tool declarations and the workspace
  // instruction state when they first appear or change. These are
  // context records (not chat content) consumed by the Context view.
  const tools = state.agent.state.tools;
  const toolsJson = toolDefinitionsJson(tools);
  if (toolsJson !== state.lastRecordedTools) {
    turn.push({ role: "tools", contentJson: JSON.stringify({ tools: JSON.parse(toolsJson) }), createdAt: startedAt });
    markers.lastRecordedTools = toolsJson;
  }
  if (supportsWorkspaceRead && state.instructions) {
    const instructions = state.instructions;
    const digest = `${instructions.status}:${instructions.digest}:${instructions.observedBytes}`;
    if (digest !== state.lastRecordedInstructionsDigest) {
      turn.push({
        role: "instructions",
        contentJson: JSON.stringify({
          label: instructions.path ? instructions.path.split("/").pop() : "Instructions",
          source: instructions.path || INSTRUCTION_PATH,
          status: instructions.status,
          content: instructions.content,
          digest: instructions.digest,
          maxBytes: instructions.maxBytes,
          observedBytes: instructions.observedBytes,
        }),
        createdAt: startedAt,
      });
      markers.lastRecordedInstructionsDigest = digest;
    }
  }
  // Persist the session's FROZEN LLM triple as a transcript
  // "config" message whenever it differs from the last one
  // recorded (first turn of a fresh session, or a pre-config-turn
  // transcript resumed with a different resolution). Placed after
  // the system message, before the user message. The triple is
  // recorded faithfully as-is — api_key may be "".
  const llmSnapshot = {
    api_key: state.llm.apiKey ?? "",
    base_url: state.llm.baseUrl,
    model: state.llm.model,
  };
  const llmJson = JSON.stringify(llmSnapshot);
  if (llmJson !== state.lastRecordedLlm) {
    turn.push({ role: "config", contentJson: JSON.stringify({ llm: llmSnapshot }), createdAt: startedAt });
    markers.lastRecordedLlm = llmJson;
  }
  turn.push({ role: "user", contentJson: JSON.stringify({ content, ...(attachments?.length ? { attachments } : {}) }), createdAt: startedAt });
  if (assistantText) {
    // Persist the turn's token usage (the same counts sent in the
    // SSE done frame) next to the assistant text so the console can
    // show historical usage; the key is omitted when the provider
    // reported none.
    const payload: { content: string; usage?: { input_tokens: number; output_tokens: number } } = {
      content: assistantText,
    };
    if (inputTokens > 0 || outputTokens > 0) {
      payload.usage = { input_tokens: inputTokens, output_tokens: outputTokens };
    }
    turn.push({ role: "assistant", contentJson: JSON.stringify(payload), createdAt: now });
  }
  turn.push(...toolMessages);
  return { turn, markers };
}
