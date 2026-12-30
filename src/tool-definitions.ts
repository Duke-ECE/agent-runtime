/**
 * Stable, model-facing tool declaration snapshot for the session context
 * transcript. The executable fields (execute, label, hooks) are intentionally
 * excluded; only what the model sees (name, description, JSON Schema
 * parameters, and constrained-sampling config when present) is retained.
 */
export interface ToolDefinition {
  name: string;
  description: string;
  parameters: unknown;
  constrainedSampling?: unknown;
}

export function toolDefinitions(tools: ReadonlyArray<{ name: string; description?: string; parameters?: unknown; constrainedSampling?: unknown }>): ToolDefinition[] {
  return tools
    .map((tool) => ({
      name: tool.name,
      description: typeof tool.description === "string" ? tool.description : "",
      parameters: jsonSafe(tool.parameters ?? { type: "object" }),
      ...(tool.constrainedSampling === undefined ? {} : { constrainedSampling: jsonSafe(tool.constrainedSampling) }),
    }))
    .sort((left, right) => left.name.localeCompare(right.name));
}

function jsonSafe(value: unknown): unknown {
  try {
    return JSON.parse(JSON.stringify(value));
  } catch {
    return {};
  }
}

export function toolDefinitionsJson(tools: ReadonlyArray<{ name: string; description?: string; parameters?: unknown; constrainedSampling?: unknown }>): string {
  return JSON.stringify(toolDefinitions(tools));
}