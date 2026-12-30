import assert from "node:assert/strict";
import { test } from "node:test";
import { normalizeProjectAttachments, withProjectAttachments } from "../src/project-attachments.js";

test("normalizeProjectAttachments keeps structured metadata and accepts legacy paths", () => {
  assert.deepEqual(normalizeProjectAttachments([
    { name: "notes/readme.md", path: "/workspace/uploads/b1/notes/readme.md", size: 7 },
  ]), [{ name: "notes/readme.md", path: "/workspace/uploads/b1/notes/readme.md", size: 7 }]);
  assert.deepEqual(normalizeProjectAttachments(["/workspace/uploads/b1/note.txt"]), [
    { name: "b1/note.txt", path: "/workspace/uploads/b1/note.txt", size: 0 },
  ]);
  assert.deepEqual(normalizeProjectAttachments([
    { path: "/workspace/uploads/b1/note.txt" },
  ]), [{ name: "b1/note.txt", path: "/workspace/uploads/b1/note.txt", size: 0 }]);
  assert.deepEqual(normalizeProjectAttachments([
    { name: "note.txt", path: "/workspace/uploads/b1/note.txt", size: "3" },
  ]), [{ name: "note.txt", path: "/workspace/uploads/b1/note.txt", size: 3 }]);
});

test("normalizeProjectAttachments rejects paths outside the uploads root", () => {
  assert.deepEqual(normalizeProjectAttachments([{ name: "secret", path: "/etc/passwd", size: 1 }]), []);
  assert.deepEqual(normalizeProjectAttachments([{ path: "/workspace/uploads/../etc/passwd" }]), []);
});

test("withProjectAttachments appends resolved file references", () => {
  const attachments = [{ name: "note.txt", path: "/workspace/uploads/b1/note.txt", size: 3 }];
  assert.equal(withProjectAttachments("please read", []), "please read");
  const prompt = withProjectAttachments("please read", attachments);
  assert.match(prompt, /^please read\n\nUploaded project files/);
  assert.match(prompt, /\/workspace\/uploads\/b1\/note\.txt/);
});
