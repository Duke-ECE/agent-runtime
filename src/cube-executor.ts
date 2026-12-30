import { existsSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { randomUUID } from "node:crypto";
import * as grpc from "@grpc/grpc-js";
import * as protoLoader from "@grpc/proto-loader";
import type { ToolExecutionResult, ToolExecutor } from "./tools.js";
import { withWorkspaceTurn } from "./workspace-turn.js";
import type { PermissionMode } from "./permissions.js";

type UnaryCallback = (error: grpc.ServiceError | null, response: Record<string, unknown>) => void;
type UnaryMethod = (request: Record<string, unknown>, metadata: grpc.Metadata, options: grpc.CallOptions, callback: UnaryCallback) => grpc.ClientUnaryCall;
type CubeClient = grpc.Client & Record<string, UnaryMethod>;

function protoPath(filename: string): string {
  for (const rel of [`../../proto/sandbox/v3/${filename}`, `../proto/sandbox/v3/${filename}`]) {
    const candidate = fileURLToPath(new URL(rel, import.meta.url));
    if (existsSync(candidate)) return candidate;
  }
  throw new Error("sandbox.v3 proto missing; run npm run sync-proto");
}

function stringArg(args: Record<string, unknown>, key: string): string {
  const value = args[key];
  if (typeof value !== "string") throw new Error(`${key} must be a string`);
  return value;
}

function positiveInteger(value: unknown): number | undefined {
  return typeof value === "number" && Number.isSafeInteger(value) && value > 0 ? value : undefined;
}

function unary(client: CubeClient, method: string, request: Record<string, unknown>, signal?: AbortSignal, token?: string): Promise<Record<string, unknown>> {
  if (signal?.aborted) return Promise.reject(new Error("tool canceled"));
  return new Promise((resolve, reject) => {
    let call: grpc.ClientUnaryCall;
    const onAbort = () => call.cancel();
    const metadata = new grpc.Metadata();
    if (token) metadata.set("authorization", `Bearer ${token}`);
    call = client[method](request, metadata, { deadline: Date.now() + (method === "executeWorkspaceTool" ? 180_000 : 55_000) }, (error, response) => {
      signal?.removeEventListener("abort", onAbort);
      if (error) reject(error);
      else resolve(response);
    });
    signal?.addEventListener("abort", onAbort, { once: true });
    if (signal?.aborted) call.cancel();
  });
}

function toolPayload(tool: string, args: Record<string, unknown>): Record<string, unknown> {
  switch (tool) {
    case "read":
      return {
        read: {
          path: stringArg(args, "path"),
          offset_lines: (positiveInteger(args.offset) ?? 1) - 1,
          limit_lines: positiveInteger(args.limit) ?? 0,
        },
      };
    case "write":
      return { write: { path: stringArg(args, "path"), content: stringArg(args, "content") } };
    case "bash":
      return { bash: { command: stringArg(args, "command") }, timeout_seconds: positiveInteger(args.timeout) ?? 0 };
    case "edit": {
      const edits = args.edits;
      if (!Array.isArray(edits) || edits.length === 0) throw new Error("edits must be a non-empty array");
      return {
        edit: {
          path: stringArg(args, "path"),
          edits: edits.map((item: unknown) => {
            if (!item || typeof item !== "object") throw new Error("invalid edit");
            const entry = item as Record<string, unknown>;
            return { old_text: stringArg(entry, "oldText"), new_text: stringArg(entry, "newText") };
          }),
        },
      };
    }
    default:
      throw new Error(`unknown tool: ${tool}`);
  }
}

export class CubeToolExecutor implements ToolExecutor {
  private readonly client: CubeClient;
  private readonly turns = new Map<string, Record<string, unknown> | null>();

  constructor(address: string, private readonly serviceToken?: string, private readonly managed = false) {
    if (managed && !serviceToken) throw new Error("sandbox service token is required");
    const source = protoPath(managed ? "workspace_lifecycle.proto" : "session_sandbox.proto");
    const includeDirs = [fileURLToPath(new URL("../../", `file://${source}`))];
    const definition = protoLoader.loadSync(source, { keepCase: true, longs: String, defaults: true, oneofs: true, includeDirs });
    const packageObject = grpc.loadPackageDefinition(definition) as unknown as {
      sandbox: { v3: { SessionSandboxService: grpc.ServiceClientConstructor; WorkspaceLifecycleService: grpc.ServiceClientConstructor } };
    };
    const Service = managed ? packageObject.sandbox.v3.WorkspaceLifecycleService : packageObject.sandbox.v3.SessionSandboxService;
    this.client = new Service(address, grpc.credentials.createInsecure()) as CubeClient;
  }

  close(): void { this.client.close(); }

  async closeSession(sessionId: string): Promise<void> {
    if (!sessionId || this.managed) return;
    await unary(this.client, "closeSessionSandbox", { session_id: sessionId }, undefined, this.serviceToken);
  }

  async runTurn<T>(sessionId: string, ownerId: string, run: () => Promise<T>, abort: () => void): Promise<T> {
    if (!this.managed) return run();
    if (!sessionId || !ownerId || this.turns.has(sessionId)) throw new Error("sandbox task unavailable");
    this.turns.set(sessionId, null);
    const request = { scope: { session_id: sessionId, owner_id: ownerId }, task_id: randomUUID(), lease_token: "" };
    const call = (method: string) => unary(this.client, method, request, undefined, this.serviceToken);
    try {
      return await withWorkspaceTurn({
        begin: async () => {
          const response = await call("beginWorkspaceTask");
          const heartbeat = Number(response.heartbeat_seconds);
          if (typeof response.lease_token !== "string" || !response.lease_token || !Number.isSafeInteger(heartbeat) || heartbeat < 1 || heartbeat > 60) {
            throw new Error("invalid sandbox lease");
          }
          request.lease_token = response.lease_token;
          this.turns.set(sessionId, request);
          return heartbeat;
        },
        renew: async () => { await call("renewWorkspaceTask"); },
        end: async () => { await call("endWorkspaceTask"); },
      }, run, () => {
        this.turns.set(sessionId, null);
        abort();
      });
    } finally {
      this.turns.delete(sessionId);
    }
  }

  async readWorkspaceFile(sessionId: string, path: string): Promise<{ content: string; truncated?: boolean }> {
    if (!this.managed) return { content: await this.readLegacyWorkspaceFile(sessionId, path) };
    const turn = this.turns.get(sessionId);
    if (!turn) throw new Error("sandbox task lease is not active");
    const response = await unary(this.client, "executeWorkspaceTool", { ...turn, read: { path, offset_lines: 0, limit_lines: 0 } }, undefined, this.serviceToken);
    const exitCode = Number(response.exit_code ?? 0);
    if (exitCode !== 0) {
      const stderr = String(response.stderr ?? "");
      throw new Error(`exit code ${exitCode}${stderr ? `\n${stderr}` : ""}`);
    }
    return { content: String(response.stdout ?? ""), ...(response.truncated ? { truncated: true } : {}) };
  }

  private async readLegacyWorkspaceFile(sessionId: string, path: string): Promise<string> {
    await unary(this.client, "ensureSessionSandbox", { session_id: sessionId }, undefined, this.serviceToken);
    const response = await unary(this.client, "executeTool", { session_id: sessionId, read: { path, offset_lines: 0, limit_lines: 0 } }, undefined, this.serviceToken);
    const exitCode = Number(response.exit_code ?? 0);
    if (exitCode !== 0) {
      const stderr = String(response.stderr ?? "");
      throw new Error(`exit code ${exitCode}${stderr ? `\n${stderr}` : ""}`);
    }
    return String(response.stdout ?? "");
  }

  async execute(
    tool: string,
    args: Record<string, unknown>,
    signal?: AbortSignal,
    sessionId?: string,
    permissionMode?: PermissionMode,
  ): Promise<ToolExecutionResult> {
    if (!sessionId) return { ok: false, error: "session id is required for sandbox tools" };
    try {
      const payload = toolPayload(tool, args);
      const mode = permissionMode ? { permission_mode: permissionMode } : {};
      let response: Record<string, unknown>;
      if (this.managed) {
        const turn = this.turns.get(sessionId);
        if (!turn) return { ok: false, error: "sandbox task lease is not active" };
        response = await unary(this.client, "executeWorkspaceTool", { ...turn, ...mode, ...payload }, signal, this.serviceToken);
      } else {
        await unary(this.client, "ensureSessionSandbox", { session_id: sessionId }, signal, this.serviceToken);
        response = await unary(this.client, "executeTool", { session_id: sessionId, ...mode, ...payload }, signal, this.serviceToken);
      }
      const exitCode = Number(response.exit_code ?? 0);
      const stdout = String(response.stdout ?? "");
      const stderr = String(response.stderr ?? "");
      const output = [stdout, stderr].filter(Boolean).join(stderr && stdout ? "\n" : "");
      if (exitCode !== 0) return { ok: false, error: `exit code ${exitCode}${output ? `\n${output}` : ""}` };
      if (tool === "write") return { ok: true, output: `Wrote ${stringArg(args, "path")}` };
      if (tool === "edit") return { ok: true, output: `Edited ${stringArg(args, "path")}` };
      return { ok: true, output: output + (response.truncated ? "\n[output truncated]" : "") };
    } catch (error) {
      return { ok: false, error: error instanceof Error ? error.message : String(error) };
    }
  }
}
