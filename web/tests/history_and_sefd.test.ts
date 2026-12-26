import assert from "node:assert/strict";
import { test } from "node:test";
import { emptyHistory, pushHistory, redoHistory, undoHistory } from "../src/utils/history.ts";
import {
  generatedSefdName,
  hasLiteratureSefd,
  isGeneratedSefdFile,
} from "../src/utils/planner.ts";

test("undo/redo history tracks edits, truncates future on branch, and respects maxDepth", () => {
  const s0 = { title: "v0", freq: 1400 };
  const s1 = { title: "v1", freq: 1500 };
  const s2 = { title: "v2", freq: 1600 };
  const s3 = { title: "v3", freq: 1700 };

  let h = emptyHistory(s0);
  // Structurally identical edits are ignored.
  const same = pushHistory(h, s0, { freq: 1400, title: "v0" });
  assert.equal(same.past.length, 0);

  // Push two edits and undo both.
  h = { present: s1, ...pushHistory(h, s0, s1) };
  h = { present: s2, ...pushHistory(h, s1, s2) };
  assert.equal(h.past.length, 2);
  assert.equal(h.future.length, 0);

  const u1 = undoHistory(h, h.present!);
  assert.ok(u1);
  assert.deepEqual(u1.current, s1);
  assert.equal(u1.stack.past.length, 1);
  assert.equal(u1.stack.future.length, 1);

  // Redo restores s2.
  const r1 = redoHistory(u1.stack, u1.current);
  assert.ok(r1);
  assert.deepEqual(r1.current, s2);
  assert.equal(r1.stack.future.length, 0);

  // Undo then push a new branch clears future.
  const u2 = undoHistory(r1.stack, r1.current)!;
  const branched = pushHistory(u2.stack, u2.current, s3);
  assert.equal(branched.future.length, 0);
  assert.deepEqual(branched.past, [s0, s1]);

  // Undo at beginning returns null; redo at end returns null.
  assert.equal(undoHistory({ past: [], future: [] }, s0), null);
  assert.equal(redoHistory({ past: [s0], future: [] }, s1), null);

  // maxDepth trims oldest history entries.
  let capped = { past: [] as number[], future: [] as number[] };
  for (let i = 0; i < 6; i++) {
    capped = pushHistory(capped, i, i + 1, 3);
  }
  assert.deepEqual(capped.past, [3, 4, 5]);
});

test("literature SEFD helpers recognize the 5 newly cited observatories and generate expected slugs", () => {
  for (const obs of ["LOFAR", "ATCA", "ALMA", "CARMA", "SMA"]) {
    assert.equal(hasLiteratureSefd(undefined, obs), true, obs);
  }
  assert.equal(hasLiteratureSefd(undefined, "GMRT"), false);

  assert.equal(generatedSefdName("SKA-LOW-AA2", "LOW"), "ska-low-aa2-bandLOW-sefd.json");
  assert.equal(generatedSefdName("LOFAR", "HBA", "dutch"), "lofar-dutch-bandHBA-sefd.json");
  assert.equal(generatedSefdName("LOFAR", "HBA", "ilt"), "lofar-ilt-bandHBA-sefd.json");
  assert.equal(generatedSefdName("ATCA", "16cm"), "atca-band16cm-sefd.json");
  assert.equal(generatedSefdName("ALMA", "6"), "alma-band6-sefd.json");
  assert.equal(generatedSefdName("CARMA", "1mm"), "carma-band1mm-sefd.json");
  assert.equal(generatedSefdName("SMA", "230"), "sma-band230-sefd.json");

  assert.equal(isGeneratedSefdFile("lofar-dutch-bandHBA-sefd.json"), true);
  assert.equal(isGeneratedSefdFile("alma-band6-sefd.json"), true);
  assert.equal(isGeneratedSefdFile("ska-mid-aa2-band2-sefd.json"), true);
  assert.equal(isGeneratedSefdFile("data/sefd/meerkat-sefd-Lband.json"), false);
  assert.equal(isGeneratedSefdFile("custom-my-sefd.json"), false);
});
