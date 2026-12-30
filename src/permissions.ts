/**
 * Per-session file-access presets. The wire values match DSH's workspace
 * modes: "read-only" exposes inspection only, while "workspace-write" keeps
 * the existing read/write/bash/edit tool behavior.
 */

export type PermissionMode = "read-only" | "workspace-write";

export const DEFAULT_PERMISSION_MODE: PermissionMode = "workspace-write";

/** Parse a wire value. An empty/absent legacy value means workspace-write. */
export function parsePermissionMode(value: unknown): PermissionMode | undefined {
  if (value === undefined || value === null || value === "") return DEFAULT_PERMISSION_MODE;
  return value === "read-only" || value === "workspace-write" ? value : undefined;
}

/** Tools that can mutate the workspace or execute arbitrary commands. */
export function isMutatingTool(name: string): boolean {
  return name === "write" || name === "bash" || name === "edit";
}

/**
 * Apply the session's tool whitelist and permission mode to a built-in tool
 * list. An empty whitelist means all built-ins. The read-only mode removes
 * mutating tools: bash is not confined to a read-only mount, so allowing it
 * would make the preset advisory rather than an execution boundary.
 */
export function toolsForPermission<T extends { name: string }>(
  tools: readonly T[],
  toolNames: readonly string[] | undefined,
  mode: PermissionMode,
): T[] {
  const whitelisted = !toolNames || toolNames.length === 0
    ? tools.slice()
    : tools.filter((tool) => toolNames.includes(tool.name));
  return mode === "read-only" ? whitelisted.filter((tool) => !isMutatingTool(tool.name)) : whitelisted;
}

/**
 * Human-readable policy injected as a request-time system section. The tool
 * list is the enforcement boundary; this text keeps the model from treating
 * the absence (or presence) of mutating tools as an accident, especially
 * after a live switch.
 */
export function permissionPolicyText(mode: PermissionMode): string {
  if (mode === "read-only") {
    return "Current file access mode: read-only. Only file inspection is available; file edits and shell commands are disabled.";
  }
  return "Current file access mode: workspace-write. File edits and shell commands are allowed within the project workspace.";
}
