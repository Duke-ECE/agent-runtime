import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { test } from "node:test";
import * as grpc from "@grpc/grpc-js";
import * as protoLoader from "@grpc/proto-loader";
import { createRuntime, type Runtime } from "../src/server.js";
import type { ServiceConfig } from "../src/config.js";
import { permissionPolicyText, toolsForPermission } from "../src/permissions.js";

function resolveProtoPath(): string {
  for (const rel of ["../../proto/runtime/v1/agent.proto", "../proto/runtime/v1/agent.proto"]) {
    const candidate = fileURLToPath(new URL(rel, import.meta.url));
    if (existsSync(candidate)) return candidate;
  }
  throw new Error("proto/runtime/v1/agent.proto not found");
}

const TEST_CONFIG: ServiceConfig = {
  port: 0,
  maxSessions: 20,
  sessionTtlMinutes: 30,
  llm: { apiKey: undefined, baseUrl: "http://127.0.0.1:1/v1", model: "test-model" },
  hydrationMaxTurns: 50,
};

test("permission policy and tool filtering keep read-only inspection separate from writes", () => {
  const tools = ["read", "write", "bash", "edit"].map((name) => ({ name }));
  assert.deepEqual(toolsForPermission(tools, undefined, "read-only").map((tool) => tool.name), ["read"]);
  assert.deepEqual(toolsForPermission(tools, ["read", "edit"], "read-only").map((tool) => tool.name), ["read"]);
  assert.deepEqual(toolsForPermission(tools, undefined, "workspace-write").map((tool) => tool.name), ["read", "write", "bash", "edit"]);
  assert.match(permissionPolicyText("read-only"), /file edits and shell commands are disabled/);
  assert.match(permissionPolicyText("workspace-write"), /allowed within the project workspace/);
});

async function setup(t: import("node:test").TestContext): Promise<{
  runtime: Runtime;
  createSession: (req: unknown) => Promise<{ session_id: string }>;
  setSessionPermission: (req: unknown) => Promise<unknown>;
}> {
  const runtime = createRuntime(TEST_CONFIG);
  const port = await new Promise<number>((resolve, reject) => {
    runtime.server.bindAsync("127.0.0.1:0", grpc.ServerCredentials.createInsecure(), (err, p) =>
      err ? reject(err) : resolve(p),
    );
  });
  const packageDefinition = protoLoader.loadSync(resolveProtoPath(), {
    keepCase: true,
    longs: String,
    enums: String,
    defaults: true,
    oneofs: true,
  });
  const proto = grpc.loadPackageDefinition(packageDefinition) as any;
  const raw = new proto.runtime.v1.AgentService(
    `127.0.0.1:${port}`,
    grpc.credentials.createInsecure(),
  ) as any;

  t.after(async () => {
    raw.close();
    await new Promise<void>((resolve) => runtime.server.tryShutdown(() => resolve()));
  });

  const unary = (method: string) => (req: unknown): Promise<any> =>
    new Promise((resolve, reject) => {
      raw[method](req, (err: grpc.ServiceError | null, res: unknown) => (err ? reject(err) : resolve(res)));
    });
  return {
    runtime,
    createSession: unary("createSession"),
    setSessionPermission: unary("setSessionPermission"),
  };
}

function toolNames(runtime: Runtime, sessionId: string): string[] {
  return runtime.sessions.get(sessionId).agent.agent.state.tools.map((tool) => tool.name);
}

test("SetSessionPermission updates the live tool set and permission mode", async (t) => {
  const { runtime, createSession, setSessionPermission } = await setup(t);
  const created = await createSession({
    user_id: "alice",
    tools: ["read", "write", "bash", "edit"],
  });
  assert.deepEqual(toolNames(runtime, created.session_id), ["read", "write", "bash", "edit"]);

  await setSessionPermission({
    session_id: created.session_id,
    user_id: "alice",
    permission_mode: "read-only",
  });
  assert.deepEqual(toolNames(runtime, created.session_id), ["read"]);
  assert.equal(runtime.sessions.get(created.session_id).agent.permissionMode, "read-only");

  await setSessionPermission({
    session_id: created.session_id,
    user_id: "alice",
    permission_mode: "workspace-write",
  });
  assert.deepEqual(toolNames(runtime, created.session_id), ["read", "write", "bash", "edit"]);
  assert.equal(runtime.sessions.get(created.session_id).agent.permissionMode, "workspace-write");
});

test("SetSessionPermission rejects an in-progress turn and foreign owners", async (t) => {
  const { runtime, createSession, setSessionPermission } = await setup(t);
  const created = await createSession({ user_id: "alice" });

  await assert.rejects(
    setSessionPermission({
      session_id: created.session_id,
      user_id: "bob",
      permission_mode: "read-only",
    }),
    (err: unknown) => {
      assert.equal((err as grpc.ServiceError).code, grpc.status.PERMISSION_DENIED);
      return true;
    },
  );

  runtime.sessions.get(created.session_id).agent.turnInProgress = true;
  await assert.rejects(
    setSessionPermission({
      session_id: created.session_id,
      user_id: "alice",
      permission_mode: "read-only",
    }),
    (err: unknown) => {
      assert.equal((err as grpc.ServiceError).code, grpc.status.FAILED_PRECONDITION);
      return true;
    },
  );
  assert.deepEqual(toolNames(runtime, created.session_id), ["read", "write", "bash", "edit"]);
});

test("SetSessionPermission is a successful no-op for a session that is not live", async (t) => {
  const { setSessionPermission } = await setup(t);
  assert.deepEqual(
    await setSessionPermission({
      session_id: "sess-not-live",
      permission_mode: "read-only",
    }),
    {},
  );
});
