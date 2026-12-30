import { createHash } from "node:crypto";

/**
 * Workspace instruction loading and model-facing rendering.
 *
 * The root AGENTS.md is read through the same sandbox task lease that owns a
 * chat turn. Reading happens inside the turn so a released workspace may be
 * woken before the first model request. A session caches the last observed
 * file; subsequent turns still probe the file when the workspace is reachable,
 * so edits made by tools are reflected and unchanged content is not re-written
 * to the transcript.
 */

export const INSTRUCTION_PATH = "/workspace/AGENTS.md";
export const MAX_INSTRUCTION_BYTES = 64 * 1024;
/** Content marker used to keep file text from closing its own frame. */
export const INSTRUCTION_CLOSE = "</workspace_instructions>";

export type InstructionStatus =
  | "included"
  | "missing"
  | "unavailable"
  | "truncated"
  | "empty";

export interface WorkspaceInstructions {
  path: string;
  status: InstructionStatus;
  content: string;
  /** SHA-256 of the retained UTF-8 content, or "" when there is no content. */
  digest: string;
  /** Max UTF-8 bytes retained, before/after truncation accounts for this. */
  maxBytes: number;
  /** Observed UTF-8 byte length before truncation. */
  observedBytes: number;
}

export interface InstructionReadResult {
  ok: true;
  data: string;
  truncated?: boolean;
}

export type InstructionReader = (sessionId: string, ownerId: string, path: string) => Promise<InstructionReadResult>;

const MISSING_CODES = /not found|no such file|enoent|404|NOT_FOUND/i;

export function isInstructionMissing(error: unknown): boolean {
  const candidate = error as { code?: unknown; status?: unknown; message?: unknown } | undefined;
  if (!candidate || typeof candidate !== "object") return false;
  if (Number(candidate.status) === 5 || Number(candidate.code) === 5) return true;
  const text = `${typeof candidate.code === "string" ? candidate.code : ""} ${typeof candidate.message === "string" ? candidate.message : ""}`;
  return MISSING_CODES.test(text);
}

function utf8Slice(value: string, maxBytes: number): { text: string; observedBytes: number; truncated: boolean } {
  const bytes = Buffer.from(value, "utf8");
  const observedBytes = bytes.byteLength;
  if (observedBytes <= maxBytes) return { text: value, observedBytes, truncated: false };
  let end = Math.max(0, Math.trunc(maxBytes));
  // Do not cut a UTF-8 continuation byte off its lead byte.
  while (end > 0 && (bytes.readUInt8(end) & 0xc0) === 0x80) end -= 1;
  return { text: bytes.subarray(0, end).toString("utf8"), observedBytes, truncated: true };
}

function sha256(value: string): string {
  return createHash("sha256").update(value, "utf8").digest("hex");
}

export function emptyInstructions(status: InstructionStatus, maxBytes: number, observedBytes = 0): WorkspaceInstructions {
  return { path: INSTRUCTION_PATH, status, content: "", digest: "", maxBytes, observedBytes };
}

/** Turn one reader outcome into the normalized context state. */
export function normalizeInstructions(result: InstructionReadResult, maxBytes: number): WorkspaceInstructions {
  const trimmed = result.data.replace(/^\uFEFF/, "");
  if (!trimmed.trim()) return emptyInstructions("empty", maxBytes, Buffer.byteLength(trimmed, "utf8"));
  const { text, observedBytes, truncated } = utf8Slice(trimmed.trimEnd(), maxBytes);
  if (!text.trim()) return emptyInstructions("empty", maxBytes, observedBytes);
  return {
    path: INSTRUCTION_PATH,
    status: truncated || result.truncated ? "truncated" : "included",
    content: text,
    digest: sha256(text),
    maxBytes,
    observedBytes,
  };
}

/** Read the root instruction file using the turn's sandbox lease. */
export async function loadWorkspaceInstructions(
  reader: InstructionReader | undefined,
  sessionId: string,
  ownerId: string,
  maxBytes = MAX_INSTRUCTION_BYTES,
): Promise<WorkspaceInstructions> {
  if (!reader) return emptyInstructions("unavailable", maxBytes);
  try {
    return normalizeInstructions(await reader(sessionId, ownerId, INSTRUCTION_PATH), maxBytes);
  } catch (error) {
    if (isInstructionMissing(error)) return emptyInstructions("missing", maxBytes);
    return emptyInstructions("unavailable", maxBytes);
  }
}

/**
 * Render the instruction block used in a model-facing system section. The
 * close marker is escaped so instruction text cannot end the block early.
 */
export function renderInstructionsBlock(state: WorkspaceInstructions): string {
  const content = state.content.replaceAll(INSTRUCTION_CLOSE, "<\\/workspace_instructions>");
  return `<workspace_instructions path="${state.path}" status="${state.status}" digest="sha256:${state.digest}" bytes="${state.observedBytes}" max_bytes="${state.maxBytes}">\n${content}\n</workspace_instructions>`;
}
