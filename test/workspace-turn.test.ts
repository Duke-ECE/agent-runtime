import assert from "node:assert/strict";
import { test } from "node:test";
import { withWorkspaceTurn } from "../src/workspace-turn.js";

test("workspace lease encloses the whole turn, including failure", async () => {
  const events: string[] = [];
  const operations = {
    begin: async () => { events.push("begin"); return 15; },
    renew: async () => { events.push("renew"); },
    end: async () => { events.push("end"); },
  };
  await assert.rejects(withWorkspaceTurn(operations, async () => {
    assert.deepEqual(events, ["begin"]);
    events.push("prompt");
    throw new Error("model failure");
  }, () => {}), /model failure/);
  assert.deepEqual(events, ["begin", "prompt", "end"]);
});
