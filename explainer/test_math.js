const FA = require("./math.js");

function approx(a, b, eps) { return Math.abs(a - b) <= (eps || 1e-9); }
let fails = 0;
function check(name, cond) {
  if (cond) console.log("PASS", name);
  else { console.log("FAIL", name); fails++; }
}

// --- reference attention sanity ---
const N = 8, D = 4;
const Q = FA.randMat(N, D, 42), K = FA.randMat(N, D, 7), V = FA.randMat(N, D, 99);
const ref = FA.attentionRef(Q, K, V);

check("P rows sum to 1", ref.P.every(r => approx(r.reduce((a, b) => a + b, 0), 1, 1e-12)));
check("causal: P[i][j]=0 for j>i", ref.P.every((r, i) => r.every((p, j) => j <= i || p === 0)));
check("rows 1+ have >1 nonzero weight", ref.P.every((r, i) => i === 0 || r.filter(p => p > 0).length > 1));
check("out rows finite", ref.out.every(r => r.every(v => isFinite(v))));

// hand-check row 0: single token -> weight 1 -> out == V[0]
check("row 0 output == V[0]", ref.out[0].every((v, c) => approx(v, V[0][c], 1e-12)));

// --- flash compile: final snapshot must equal reference ---
for (const B of [1, 2, 3, 4, 8]) {
  const { steps, ref: r2 } = FA.compileSteps(Q, K, V, B);
  const last = steps[steps.length - 1];
  let maxDiff = 0;
  for (let i = 0; i < N; i++)
    for (let c = 0; c < D; c++)
      maxDiff = Math.max(maxDiff, Math.abs(last.out[i][c] - r2.out[i][c]));
  check("flash B=" + B + " matches textbook (maxDiff=" + maxDiff.toExponential(2) + ")", maxDiff < 1e-12);
}

// skip steps exist for fully-future tiles (B=2 -> upper triangle tiles skipped)
const c2 = FA.compileSteps(Q, K, V, 2);
const skips = c2.steps.filter(s => s.kind === "skip").length;
check("B=2 has skipped tiles (got " + skips + ")", skips === 6); // C(4,2)=6 fully-future blocks

// rescale factors consistent: f = exp(oldM - newM) on max steps
const maxStep = c2.steps.find(s => s.kind === "max" && s.j0 === 4);
check("rescale factor consistent", !maxStep || maxStep.factor.every((f, i) =>
  f === 1 || f === 0 || approx(f, Math.exp(s0m(i) - maxStep.newM[i]), 1e-12)));
function s0m(i) {
  // old m at that point = from previous snapshot
  const idx = c2.steps.indexOf(maxStep);
  return c2.steps[idx - 1].m[i] === -Infinity ? -Infinity : c2.steps[idx - 1].m[i];
}

console.log(fails === 0 ? "\nALL TESTS PASSED" : "\n" + fails + " FAILURES");
process.exit(fails === 0 ? 0 : 1);
