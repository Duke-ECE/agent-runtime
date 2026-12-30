import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import * as grpc from "@grpc/grpc-js";
import * as protoLoader from "@grpc/proto-loader";
import { CubeToolExecutor } from "../src/cube-executor.js";
import { loadConfig } from "../src/config.js";

test("sandbox token configuration is separate from session-manager credentials", () => {
  assert.equal(loadConfig({ SANDBOX_SERVICE_TOKEN: "sandbox-only", SERVICE_TOKEN: "session-only" }).sandboxServiceToken, "sandbox-only");
  assert.equal(loadConfig({ SERVICE_TOKEN: "session-only" }).sandboxServiceToken, undefined);
});

test("sandbox executor authenticates ensure, execute and close without retrying denied calls", async () => {
  const definition = protoLoader.loadSync(protoPath(), { keepCase: true, longs: String, defaults: true, oneofs: true });
  const proto = grpc.loadPackageDefinition(definition) as any;
  const server = new grpc.Server();
  const seen: string[] = [];
  const handler = (method: string) => (call: grpc.ServerUnaryCall<any, any>, callback: grpc.sendUnaryData<any>) => {
    seen.push(method);
    if (call.metadata.get("authorization").join() !== "Bearer sandbox-only") {
      callback({ code: grpc.status.UNAUTHENTICATED, message: "denied" });
      return;
    }
    assert.deepEqual(call.metadata.get("x-service-token"), []);
    callback(null, { state: "SESSION_SANDBOX_STATE_READY", exit_code: 0, stdout: "authorized" });
  };
  server.addService(proto.sandbox.v3.SessionSandboxService.service, {
    ensureSessionSandbox: handler("ensure"), executeTool: handler("execute"), closeSessionSandbox: handler("close"),
  });
  const port = await new Promise<number>((resolve, reject) => server.bindAsync("127.0.0.1:0", grpc.ServerCredentials.createInsecure(), (e, p) => e ? reject(e) : resolve(p)));
  const good = new CubeToolExecutor(`127.0.0.1:${port}`, "sandbox-only");
  const bad = new CubeToolExecutor(`127.0.0.1:${port}`, "wrong");
  try {
    assert.deepEqual(await good.execute("bash", { command: "true" }, undefined, "s"), { ok: true, output: "authorized" });
    await good.closeSession("s");
    assert.deepEqual(seen, ["ensure", "execute", "close"]);
    assert.equal((await bad.execute("bash", { command: "true" }, undefined, "s")).ok, false);
    assert.deepEqual(seen, ["ensure", "execute", "close", "ensure"]);
    await assert.rejects(bad.closeSession("s"), /denied/);
  } finally { good.close(); bad.close(); server.forceShutdown(); }
});

function protoPath(): string {
  for (const rel of ["../../proto/sandbox/v3/session_sandbox.proto", "../proto/sandbox/v3/session_sandbox.proto"]) {
    const candidate = fileURLToPath(new URL(rel, import.meta.url));
    if (existsSync(candidate)) return candidate;
  }
  throw new Error("sandbox v3 proto missing");
}

test("Cube executor binds one session and maps all four tools", async () => {
  const definition = protoLoader.loadSync(protoPath(), { keepCase: true, longs: String, defaults: true, oneofs: true });
  const proto = grpc.loadPackageDefinition(definition) as any;
  const server = new grpc.Server();
  const calls: Array<Record<string, unknown>> = [];
  server.addService(proto.sandbox.v3.SessionSandboxService.service, {
    ensureSessionSandbox(call: grpc.ServerUnaryCall<any, any>, callback: grpc.sendUnaryData<any>) {
      calls.push({ method: "ensure", ...call.request });
      callback(null, { state: "SESSION_SANDBOX_STATE_READY" });
    },
    executeTool(call: grpc.ServerUnaryCall<any, any>, callback: grpc.sendUnaryData<any>) {
      calls.push({ method: "execute", ...call.request });
      callback(null, { exit_code: 0, stdout: call.request.read ? "file body" : "ok", stderr: "" });
    },
    closeSessionSandbox(call: grpc.ServerUnaryCall<any, any>, callback: grpc.sendUnaryData<any>) {
      calls.push({ method: "close", ...call.request });
      callback(null, {});
    },
  });
  const port = await new Promise<number>((resolve, reject) => server.bindAsync("127.0.0.1:0", grpc.ServerCredentials.createInsecure(), (error, bound) => error ? reject(error) : resolve(bound)));
  const executor = new CubeToolExecutor(`127.0.0.1:${port}`);
  try {
    assert.deepEqual(await executor.execute("read", { path: "a.txt", offset: 2, limit: 3 }, undefined, "sess-test", "read-only"), { ok: true, output: "file body" });
    assert.deepEqual(await executor.execute("write", { path: "a.txt", content: "new" }, undefined, "sess-test"), { ok: true, output: "Wrote a.txt" });
    assert.deepEqual(await executor.execute("bash", { command: "echo ok", timeout: 5 }, undefined, "sess-test"), { ok: true, output: "ok" });
    assert.deepEqual(await executor.execute("edit", { path: "a.txt", edits: [{ oldText: "a", newText: "b" }, { oldText: "c", newText: "d" }] }, undefined, "sess-test"), { ok: true, output: "Edited a.txt" });
    await executor.closeSession("sess-test");
    assert.equal(calls.filter((call) => call.method === "ensure").length, 4);
    assert.ok(calls.every((call) => call.session_id === "sess-test"));
    assert.deepEqual((calls.find((call) => call.read)!.read as Record<string, unknown>), { path: "a.txt", offset_lines: "1", limit_lines: "3" });
    assert.equal(calls.find((call) => call.read)!.permission_mode, "read-only");
    assert.equal((calls.find((call) => call.edit)!.edit as { edits: unknown[] }).edits.length, 2);
  } finally {
    executor.close();
    await new Promise<void>((resolve) => server.tryShutdown(() => resolve()));
  }
});

test("Cube executor cancels an in-flight tool call", async () => {
  const definition = protoLoader.loadSync(protoPath(), { keepCase: true, longs: String, defaults: true, oneofs: true });
  const proto = grpc.loadPackageDefinition(definition) as any;
  const server = new grpc.Server();
  let entered: (() => void) | undefined;
  const inTool = new Promise<void>((resolve) => { entered = resolve; });
  server.addService(proto.sandbox.v3.SessionSandboxService.service, {
    ensureSessionSandbox(_call: grpc.ServerUnaryCall<any, any>, callback: grpc.sendUnaryData<any>) { callback(null, { state: "SESSION_SANDBOX_STATE_READY" }); },
    executeTool(_call: grpc.ServerUnaryCall<any, any>, _callback: grpc.sendUnaryData<any>) { entered?.(); },
  });
  const port = await new Promise<number>((resolve, reject) => server.bindAsync("127.0.0.1:0", grpc.ServerCredentials.createInsecure(), (error, bound) => error ? reject(error) : resolve(bound)));
  const executor = new CubeToolExecutor(`127.0.0.1:${port}`);
  const controller = new AbortController();
  try {
    const result = executor.execute("bash", { command: "sleep 30" }, controller.signal, "sess-test");
    await inTool;
    controller.abort();
    assert.match((await result).error ?? "", /cancel/i);
  } finally {
    executor.close();
    server.forceShutdown();
  }
});

test("managed workspace read runs under the active turn lease", async () => {
  const definition = protoLoader.loadSync(workspaceProtoPath(), { keepCase: true, longs: String, defaults: true, oneofs: true, includeDirs: [fileURLToPath(new URL("../../proto/", import.meta.url))] });
  const proto = grpc.loadPackageDefinition(definition) as any;
  const server = new grpc.Server();
  const calls: Array<Record<string, unknown>> = [];
  server.addService(proto.sandbox.v3.WorkspaceLifecycleService.service, {
    beginWorkspaceTask(call: grpc.ServerUnaryCall<any, any>, callback: grpc.sendUnaryData<any>) {
      calls.push({ method: "begin", ...call.request });
      callback(null, { lease_token: "lease-1", heartbeat_seconds: 15 });
    },
    renewWorkspaceTask(call: grpc.ServerUnaryCall<any, any>, callback: grpc.sendUnaryData<any>) {
      calls.push({ method: "renew", ...call.request });
      callback(null, {});
    },
    endWorkspaceTask(call: grpc.ServerUnaryCall<any, any>, callback: grpc.sendUnaryData<any>) {
      calls.push({ method: "end", ...call.request });
      callback(null, {});
    },
    executeWorkspaceTool(call: grpc.ServerUnaryCall<any, any>, callback: grpc.sendUnaryData<any>) {
      calls.push({ method: "execute", ...call.request });
      callback(null, { exit_code: 0, stdout: "# agents rules", stderr: "" });
    },
  });
  const port = await new Promise<number>((resolve, reject) =>
    server.bindAsync("127.0.0.1:0", grpc.ServerCredentials.createInsecure(), (error, bound) => error ? reject(error) : resolve(bound)));
  const executor = new CubeToolExecutor(`127.0.0.1:${port}`, "sandbox-only", true);
  try {
    await assert.rejects(executor.readWorkspaceFile("sess", "/workspace/AGENTS.md"), /lease is not active/);
    let read: { content: string; truncated?: boolean } | undefined;
    await executor.runTurn("sess", "owner", async () => {
      read = await executor.readWorkspaceFile("sess", "/workspace/AGENTS.md");
      return undefined;
    }, () => {});
    assert.deepEqual(read, { content: "# agents rules" });
    assert.deepEqual(calls.map((c) => c.method), ["begin", "execute", "end"]);
    const execute = calls.find((c) => c.method === "execute")!;
    assert.equal(execute.task_id, calls[0].task_id);
    assert.equal(execute.lease_token, "lease-1");
  } finally {
    executor.close();
    await new Promise<void>((resolve) => server.tryShutdown(() => resolve()));
  }
});

function workspaceProtoPath(): string {
  for (const rel of ["../../proto/sandbox/v3/workspace_lifecycle.proto", "../proto/sandbox/v3/workspace_lifecycle.proto"]) {
    const candidate = fileURLToPath(new URL(rel, import.meta.url));
    if (existsSync(candidate)) return candidate;
  }
  throw new Error("workspace lifecycle proto missing");
}
