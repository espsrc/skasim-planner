// Run with `npm test`: Node runs TypeScript itself, no test framework is needed.
import assert from "node:assert/strict";
import { test } from "node:test";
import { fmtRaDec, fmtSkasimCenter, sig } from "../src/utils/format.ts";
import { mergeEdits, sameJson } from "../src/utils/mergeConfig.ts";
import { looksLikeCoordinates, lowTarget } from "../src/utils/target.ts";

test("edits in the Config tab are applied on top of a plan that changed meanwhile", () => {
  const base = { telescope: "VLA", observation: { frequency_mhz: 1500, n_channels: 64 }, imaging: [{ tag: "a", robust: 0 }] };
  const edited = { ...base, observation: { frequency_mhz: 1600, n_channels: 64 } };
  const current = { ...base, telescope: "MeerKAT", imaging: [{ tag: "a", robust: 1 }] };
  assert.deepEqual(mergeEdits(base, edited, current), {
    telescope: "MeerKAT", observation: { frequency_mhz: 1600, n_channels: 64 }, imaging: [{ tag: "a", robust: 1 }],
  });
  // The edit wins over a change of the same value; a removed key stays removed.
  assert.deepEqual(mergeEdits({ a: 1, b: 2 }, { a: 3 }, { a: 4, b: 2 }), { a: 3 });
  // Imaging passes are matched by tag, also after one was added or removed in the plan.
  const pass = (tag: string, robust = 0) => ({ tag, robust });
  assert.deepEqual(mergeEdits([pass("a")], [pass("a", 0.5)], [pass("a"), pass("a-copy")]), [pass("a", 0.5), pass("a-copy")]);
  assert.deepEqual(mergeEdits([pass("a"), pass("b")], [pass("a"), pass("b", 2)], [pass("b"), pass("c")]), [pass("b", 2), pass("c")]);
  assert.deepEqual(mergeEdits([pass("a"), pass("b")], [pass("b")], [pass("a", 1), pass("b", 1)]), [pass("b", 1)]);
  assert.deepEqual(mergeEdits([pass("a")], [pass("a"), pass("new")], [pass("a", 1)]), [pass("a", 1), pass("new")]);
  assert.throws(() => mergeEdits([pass("a"), pass("b")], [pass("a", 2), pass("b")], [pass("b"), pass("c")]), /no longer has it/);
  // Lists of another length cannot be matched item by item.
  assert.deepEqual(mergeEdits([1, 2], [1, 2, 3], [9, 2]), [1, 2, 3]);
  assert.ok(sameJson({ a: 1, b: [1, 2] }, { b: [1, 2], a: 1 }));
  assert.ok(!sameJson({ a: undefined }, {}));
});

test("mistyped coordinates are never taken for a source name", () => {
  for (const text of ["10h00m00s -30d", "150.1 2.2", "10:00:28.6 +02:12:21", "12h61m00s −91°"]) {
    assert.ok(looksLikeCoordinates(text), text);
  }
  for (const text of ["M31", "M 82", "NGC 5194", "3C 273", "Cygnus A"]) assert.ok(!looksLikeCoordinates(text), text);
});

test("a target that is too low gets a declination this site can see", () => {
  assert.equal(lowTarget(34.1, [150, 2.2], 15), null);
  // e-MERLIN and Dec -30: 7.1 deg at transit.
  assert.deepEqual(lowTarget(52.9, [150, -30], 15), { raDeg: 150, decDeg: 23, minElDeg: 3 });
  // Never rises: a lower limit does not help.
  assert.deepEqual(lowTarget(34.1, [75, -85], 15), { raDeg: 75, decDeg: 4, minElDeg: null });
  // From the south, the target is moved towards the south.
  assert.equal(lowTarget(-30.7, [150, 80], 15)?.decDeg, -1);
});

test("numbers and positions never show 60 seconds or exponents", () => {
  assert.equal(fmtRaDec(149.99999999, -29.99999999), "10h00m00.0s −30°00′00″");
  assert.equal(fmtSkasimCenter(359.9999999, -0.00000001).slice(0, 13), "00h00m00.00s ");
  assert.ok(!sig(1234567, 3).includes("e"));
  assert.ok(!sig(0.00001234, 3).includes("e"));
});
