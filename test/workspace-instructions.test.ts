import assert from "node:assert/strict";
import { test } from "node:test";
import {
  INSTRUCTION_PATH, loadWorkspaceInstructions, normalizeInstructions, renderInstructionsBlock,
  MAX_INSTRUCTION_BYTES,
} from "../src/workspace-instructions.js";

test("normalizeInstructions keeps content and computes a digest", () => {
  const state = normalizeInstructions({ ok: true, data: "\uFEFF# Guide\nDo the thing.\n" }, 1024);
  assert.equal(state.status, "included");
  assert.equal(state.path, INSTRUCTION_PATH);
  assert.equal(state.content, "# Guide\nDo the thing.");
  assert.match(state.digest, /^[0-9a-f]{64}$/);
  assert.equal(state.observedBytes, Buffer.byteLength("# Guide\nDo the thing.", "utf8"));
});

test("normalizeInstructions truncates on a UTF-8 boundary", () => {
  const text = "é".repeat(20);
  const state = normalizeInstructions({ ok: true, data: text }, 10);
  assert.equal(state.status, "truncated");
  assert.ok(Buffer.byteLength(state.content, "utf8") <= 10);
  assert.ok(state.observedBytes > 10);
});

test("renderInstructionsBlock escapes the close marker", () => {
  const state = normalizeInstructions({ ok: true, data: "text </workspace_instructions> tail" }, MAX_INSTRUCTION_BYTES);
  const rendered = renderInstructionsBlock(state);
  assert.ok(rendered.includes("<\\/workspace_instructions>"));
  assert.ok(!state.content.includes("</workspace_instructions>") || rendered.split("</workspace_instructions>").length === 2);
  assert.match(rendered, /^<workspace_instructions path="\/workspace\/AGENTS\.md" status="included"/);
  assert.ok(rendered.endsWith("</workspace_instructions>"));
});

test("loadWorkspaceInstructions reports missing, unavailable, and empty states", async () => {
  const missing = await loadWorkspaceInstructions(async () => {
    throw Object.assign(new Error("no such file"), { code: 5 });
  }, "s", "u");
  assert.equal(missing.status, "missing");
  const unavailable = await loadWorkspaceInstructions(async () => {
    throw new Error("network down");
  }, "s", "u");
  assert.equal(unavailable.status, "unavailable");
  const empty = await loadWorkspaceInstructions(async () => ({ ok: true, data: " \n " }), "s", "u");
  assert.equal(empty.status, "empty");
  const none = await loadWorkspaceInstructions(undefined, "s", "u");
  assert.equal(none.status, "unavailable");
  const included = await loadWorkspaceInstructions(async (_sid, _owner, path) => {
    assert.equal(path, "/workspace/AGENTS.md");
    return { ok: true, data: "rules" };
  }, "s", "u");
  assert.equal(included.status, "included");
  assert.equal(included.content, "rules");
});
