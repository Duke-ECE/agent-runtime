export interface ProjectAttachment {
  name: string;
  path: string;
  size: number;
}

/** Accept structured attachments and the legacy plain-path form. */
export function normalizeProjectAttachments(value: unknown): ProjectAttachment[] {
  if (!Array.isArray(value)) return [];
  const attachments: ProjectAttachment[] = [];
  for (const item of value) {
    if (typeof item === "string") {
      attachments.push({ name: item.startsWith("/workspace/uploads/") ? item.slice("/workspace/uploads/".length) : item, path: item, size: 0 });
      continue;
    }
    if (!item || typeof item !== "object") return [];
    const raw = item as { name?: unknown; path?: unknown; size?: unknown };
    if (typeof raw.path !== "string" || !raw.path.startsWith("/workspace/uploads/")
      || raw.path.split("/").some((part) => part === "." || part === "..")) return [];
    const name = typeof raw.name === "string" && raw.name ? raw.name : raw.path.slice(raw.path.indexOf("/workspace/uploads/") + "/workspace/uploads/".length);
    const numericSize = typeof raw.size === "number" ? raw.size : typeof raw.size === "string" && raw.size !== "" ? Number(raw.size) : 0;
    const size = Number.isFinite(numericSize) && numericSize >= 0 ? numericSize : 0;
    attachments.push({ name, path: raw.path, size });
  }
  return attachments;
}

export function withProjectAttachments(content: string, attachments: ProjectAttachment[]): string {
  return attachments.length
    ? `${content}\n\nUploaded project files attached to this turn (JSON): ${JSON.stringify(attachments)}`
    : content;
}
