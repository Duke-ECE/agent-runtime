import assert from "node:assert/strict";
import { createServer, type Server as HttpServer } from "node:http";
import type { AddressInfo } from "node:net";
import { existsSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { test } from "node:test";
import * as grpc from "@grpc/grpc-js";
import * as protoLoader from "@grpc/proto-loader";
import { createRuntime } from "../src/server.js";
import type { ServiceConfig } from "../src/config.js";
import type { ToolExecutor } from "../src/tools.js";
import { buildTools } from "../src/tools.js";
import { toolDefinitionsJson } from "../src/tool-definitions.js";
import { createHash } from "node:crypto";

function loadProto(rel: string): any {
  for (const base of ["../../", "../"]) {
    const candidate = fileURLToPath(new URL(base + rel, import.meta.url));
    if (existsSync(candidate)) {
      return grpc.loadPackageDefinition(protoLoader.loadSync(candidate, {
        keepCase: true, longs: String, enums: String, defaults: true, oneofs: true,
      }));
    }
  }
  throw new Error(`${rel} not found`);
}

function chunk(delta: Record<string, unknown>, finishReason: string | null = null, usage?: unknown) {
  return {
    id: "chatcmpl-test", object: "chat.completion.chunk", created: 0, model: "test-model",
    choices: [{ index: 0, delta, finish_reason: finishReason }],
    ...(usage ? { usage } : {}),
  };
}

const USAGE = { prompt_tokens: 3, completion_tokens: 2, total_tokens: 5 };

function sse(...parts: unknown[]): string {
  return parts.map((p) => `data: ${JSON.stringify(p)}\n\n`).join("") + "data: [DONE]\n\n";
}

function textReply(text: string, delayMs = 0): { sse: string; delayMs: number } {
  return {
    delayMs,
    sse: sse(
      chunk({ role: "assistant", content: text }),
      chunk({}, "stop", USAGE),
    ),
  };
}

/** Fake LLM endpoint that records each request body and replies with SSE. */
async function startFakeLlm(): Promise<{
  url: string;
  bodies: () => Array<Record<string, unknown>>;
  close: () => Promise<void>;
}> {
  const bodies: Array<Record<string, unknown>> = [];
  const server: HttpServer = createServer((req, res) => {
    let raw = "";
    req.on("data", (part) => { raw += String(part); });
    req.on("end", () => {
      try { bodies.push(JSON.parse(raw)); } catch { bodies.push({}); }
      res.writeHead(200, { "content-type": "text/event-stream" });
      res.end(textReply(`reply ${bodies.length}`).sse);
    });
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address() as AddressInfo;
  return {
    url: `http://127.0.0.1:${port}/v1`,
    bodies: () => bodies,
    close: () => new Promise((resolve) => server.close(() => resolve())),
  };
}

interface AppendCall {
  session_id: string;
  user_id: string;
  messages: Array<{ role: string; content_json: string; created_at: string }>;
}

async function startFakeSessionManager(transcript: Array<{ seq: number; role: string; content_json: string; created_at: string }> = []): Promise<{
  addr: string;
  appends: AppendCall[];
  close: () => Promise<void>;
}> {
  const appends: AppendCall[] = [];
  const proto = loadProto("proto/session/v1/session.proto");
  const server = new grpc.Server();
  const unimplemented = (_call: grpc.ServerUnaryCall<any, any>, callback: grpc.sendUnaryData<any>) =>
    callback(Object.assign(new Error("unimplemented"), { code: grpc.status.UNIMPLEMENTED }), null);
  server.addService(proto.session.v1.SessionService.service, {
    createSession: unimplemented, getSession: unimplemented, listSessions: unimplemented,
    endSession: unimplemented, deleteSession: unimplemented,
    setTitle: unimplemented,
    getTranscript(_call: grpc.ServerUnaryCall<any, any>, callback: grpc.sendUnaryData<any>) {
      callback(null, { messages: transcript, has_more: false });
    },
    appendTurn(call: grpc.ServerUnaryCall<any, any>, callback: grpc.sendUnaryData<any>) {
      appends.push(JSON.parse(JSON.stringify(call.request)));
      callback(null, {});
    },
  });
  const port = await new Promise<number>((resolve, reject) => {
    server.bindAsync("127.0.0.1:0", grpc.ServerCredentials.createInsecure(), (err, p) => err ? reject(err) : resolve(p));
  });
  return {
    addr: `127.0.0.1:${port}`,
    appends,
    close: () => new Promise((resolve) => server.tryShutdown(() => resolve())),
  };
}

class FakeWorkspaceExecutor implements ToolExecutor {
  constructor(public file: { content: string } | { error: Error }) {}
  async execute() { return { ok: false, error: "not used" }; }
  async readWorkspaceFile(_sessionId: string, path: string) {
    assert.equal(path, "/workspace/AGENTS.md");
    if ("error" in this.file) throw this.file.error;
    return { content: this.file.content };
  }
}

async function setup(
  t: import("node:test").TestContext,
  file: { content: string } | { error: Error },
  transcript: Array<{ seq: number; role: string; content_json: string; created_at: string }> = [],
) {
  const llm = await startFakeLlm();
  const sessionManager = await startFakeSessionManager(transcript);
  const executor = new FakeWorkspaceExecutor(file);
  const config: ServiceConfig = {
    port: 0, maxSessions: 20, sessionTtlMinutes: 30,
    llm: { apiKey: "test-key", baseUrl: llm.url, model: "test-model" },
    sessionManagerAddr: sessionManager.addr, serviceToken: "test-token",
    hydrationMaxTurns: 50,
  };
  const { server } = createRuntime(config, executor, { titleGenerator: () => Promise.resolve("") });
  const port = await new Promise<number>((resolve, reject) => {
    server.bindAsync("127.0.0.1:0", grpc.ServerCredentials.createInsecure(), (err, p) => err ? reject(err) : resolve(p));
  });
  const proto = loadProto("proto/runtime/v1/agent.proto");
  const raw = new proto.runtime.v1.AgentService(`127.0.0.1:${port}`, grpc.credentials.createInsecure()) as any;
  t.after(async () => {
    raw.close();
    await new Promise<void>((resolve) => server.tryShutdown(() => resolve()));
    await sessionManager.close();
    await llm.close();
  });
  const createSession = (req: unknown): Promise<{ session_id: string }> =>
    new Promise((resolve, reject) => raw.createSession(req, (err: grpc.ServiceError | null, res: { session_id: string }) =>
      err ? reject(err) : resolve(res)));
  const chat = (req: unknown): Promise<any[]> =>
    new Promise((resolve, reject) => {
      const events: any[] = [];
      raw.chat(req).on("data", (e: unknown) => events.push(e)).on("end", () => resolve(events)).on("error", reject);
    });
  return { createSession, chat, appends: sessionManager.appends, bodies: llm.bodies, executor };
}

async function waitFor(cond: () => boolean, timeoutMs = 2_000): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (!cond()) {
    if (Date.now() > deadline) throw new Error("timed out waiting for condition");
    await new Promise((r) => setTimeout(r, 10));
  }
}

test("workspace AGENTS.md is injected into the model system section and recorded once", async (t) => {
  const { createSession, chat, appends, bodies } = await setup(t, { content: "# rules\nUse tests.\n" });
  const { session_id } = await createSession({ user_id: "alice", system_prompt: "You are a helper." });
  await chat({ session_id, content: "hi", user_id: "alice" });
  await waitFor(() => appends.length === 1);

  // The model request carries the instructions as a section of the system prompt.
  const request = bodies()[0] as { messages: Array<{ role: string; content: string }> };
  const system = request.messages.find((m) => m.role === "system");
  assert.ok(system, "system message expected");
  assert.match(system.content, /You are a helper\./);
  assert.match(system.content, /<workspace_instructions path="\/workspace\/AGENTS\.md" status="included"/);
  assert.match(system.content, /Use tests\./);

  const roles = appends[0].messages.map((m) => m.role);
  assert.deepEqual(roles, ["system", "tools", "instructions", "config", "user", "assistant"]);
  const instructions = JSON.parse(appends[0].messages[2].content_json);
  assert.equal(instructions.label, "AGENTS.md");
  assert.equal(instructions.status, "included");
  assert.equal(instructions.content, "# rules\nUse tests.");
  assert.match(instructions.digest, /^[0-9a-f]{64}$/);

  // Second turn: unchanged instruction is not recorded again.
  await chat({ session_id, content: "again", user_id: "alice" });
  await waitFor(() => appends.length === 2);
  assert.deepEqual(appends[1].messages.map((m) => m.role), ["user", "assistant"]);
});

test("changed AGENTS.md is re-probed and re-recorded on the next turn", async (t) => {
  const { createSession, chat, appends, executor } = await setup(t, { content: "first rules" });
  const { session_id } = await createSession({ user_id: "alice" });
  await chat({ session_id, content: "hi", user_id: "alice" });
  await waitFor(() => appends.length === 1);
  (executor as FakeWorkspaceExecutor).file = { content: "second rules" };
  await chat({ session_id, content: "again", user_id: "alice" });
  await waitFor(() => appends.length === 2);
  const roles = appends[1].messages.map((m) => m.role);
  assert.deepEqual(roles, ["instructions", "user", "assistant"]);
  assert.equal(JSON.parse(appends[1].messages[0].content_json).content, "second rules");
});

test("missing instruction file is not injected and records a missing state once", async (t) => {
  const { createSession, chat, appends, bodies } = await setup(t, {
    error: Object.assign(new Error("no such file"), { code: 5 }),
  });
  const { session_id } = await createSession({ user_id: "alice", system_prompt: "base" });
  await chat({ session_id, content: "hi", user_id: "alice" });
  await waitFor(() => appends.length === 1);
  const request = bodies()[0] as { messages: Array<{ role: string; content: string }> };
  const system = request.messages.find((m) => m.role === "system");
  assert.ok(system && !system.content.includes("workspace_instructions"));
  const instructions = appends[0].messages.find((m) => m.role === "instructions");
  assert.ok(instructions);
  const payload = JSON.parse(instructions.content_json);
  assert.equal(payload.status, "missing");
  assert.equal(payload.content, "");

  await chat({ session_id, content: "again", user_id: "alice" });
  await waitFor(() => appends.length === 2);
  assert.deepEqual(appends[1].messages.map((m) => m.role), ["user", "assistant"]);
});

test("hydration reuses matching tool and instruction records", async (t) => {
  const content = "# rules\nUse tests.";
  const digest = createHash("sha256").update(content, "utf8").digest("hex");
  const toolsJson = toolDefinitionsJson(buildTools({ execute: async () => ({ ok: false }) }));
  const transcript = [
    { seq: 1, role: "system", content_json: JSON.stringify({ content: "base prompt" }), created_at: "2026-01-01T00:00:00.000Z" },
    { seq: 2, role: "tools", content_json: JSON.stringify({ tools: JSON.parse(toolsJson) }), created_at: "2026-01-01T00:00:00.000Z" },
    { seq: 3, role: "instructions", content_json: JSON.stringify({
      label: "AGENTS.md", source: "/workspace/AGENTS.md", status: "included", content,
      digest, maxBytes: 65536, observedBytes: Buffer.byteLength(content, "utf8"),
    }), created_at: "2026-01-01T00:00:00.000Z" },
    { seq: 4, role: "user", content_json: JSON.stringify({ content: "hi" }), created_at: "2026-01-01T00:00:00.000Z" },
    { seq: 5, role: "assistant", content_json: JSON.stringify({ content: "hello" }), created_at: "2026-01-01T00:00:00.000Z" },
  ];
  const { createSession, chat, appends } = await setup(t, { content }, transcript);
  const { session_id } = await createSession({ user_id: "alice", session_id: "sess-hydrated" });
  assert.equal(session_id, "sess-hydrated");

  await chat({ session_id, content: "again", user_id: "alice" });
  await waitFor(() => appends.length === 1);
  const roles = appends[0].messages.map((m) => m.role);
  // Matching tool/instruction markers are reused; only the missing config
  // triple is recorded on this first resumed turn.
  assert.deepEqual(roles, ["config", "user", "assistant"]);
});
