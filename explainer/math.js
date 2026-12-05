/* Pure math for the Flash Attention explainer.
   No DOM here — so we can unit-test it with node. */
(function (global) {
  "use strict";

  // deterministic RNG so the demo is reproducible
  function mulberry32(a) {
    return function () {
      a |= 0; a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function randMat(n, d, seed, range) {
    range = range === undefined ? 1.8 : range;
    const r = mulberry32(seed);
    const M = [];
    for (let i = 0; i < n; i++) {
      const row = [];
      for (let c = 0; c < d; c++) row.push((r() * 2 - 1) * range);
      M.push(row);
    }
    return M;
  }

  function dot(a, b) {
    let s = 0;
    for (let i = 0; i < a.length; i++) s += a[i] * b[i];
    return s;
  }

  // scores[i][j] = q_i · k_j / sqrt(d)
  function scores(Q, K) {
    const d = Q[0].length, scale = 1 / Math.sqrt(d);
    return Q.map(function (qi) {
      return K.map(function (kj) { return dot(qi, kj) * scale; });
    });
  }

  function softmaxRow(x) {
    let m = -Infinity;
    for (let i = 0; i < x.length; i++) if (x[i] > m) m = x[i];
    const e = x.map(function (v) { return Math.exp(v - m); });
    let s = 0; for (let i = 0; i < e.length; i++) s += e[i];
    return e.map(function (v) { return v / s; });
  }

  // textbook causal attention, in the order the textbook writes it
  function attentionRef(Q, K, V) {
    const S = scores(Q, K);
    const P = S.map(function (row, i) {
      return softmaxRow(row.map(function (v, j) { return j <= i ? v : -1e9; }));
    });
    const d = V[0].length;
    const out = P.map(function (row) {
      const o = new Array(d).fill(0);
      for (let j = 0; j < row.length; j++) {
        if (row[j] === 0) continue;
        for (let c = 0; c < d; c++) o[c] += row[j] * V[j][c];
      }
      return o;
    });
    return { S: S, P: P, out: out };
  }

  /* Compile the flash-attention computation into a flat list of steps,
     each carrying a full snapshot of (m, l, o, out) AFTER the step,
     plus whatever render data the page needs. Pure data — the page renders. */
  function compileSteps(Q, K, V, B) {
    const N = Q.length, d = Q[0].length, scale = 1 / Math.sqrt(d);
    const m = new Array(N).fill(-Infinity);
    const l = new Array(N).fill(0);
    let o = []; for (let i = 0; i < N; i++) o.push(new Array(d).fill(0));
    const out = new Array(N).fill(null);
    const steps = [];

    function snap(extra) {
      const s = {
        m: m.slice(),
        l: l.slice(),
        o: o.map(function (r) { return r.slice(); }),
        out: out.slice(),
      };
      for (const k in extra) s[k] = extra[k];
      steps.push(s);
    }

    function tileValues(i0, j0) {
      // B x B values for rows i0..i0+B-1, cols j0..j0+B-1 (clipped at N)
      const rows = [];
      for (let i = i0; i < Math.min(i0 + B, N); i++) {
        const row = [];
        for (let j = j0; j < Math.min(j0 + B, N); j++) {
          const masked = j > i;
          row.push({ v: masked ? -Infinity : dot(Q[i], K[j]) * scale, masked: masked });
        }
        rows.push(row);
      }
      return rows;
    }

    snap({ kind: "intro", text: "Every query row starts with three empty notepads: running max m = −∞, running sum ℓ = 0, running output o = 0 (one o per feature column). Nothing has been read yet." });

    for (let i0 = 0; i0 < N; i0 += B) {
      const iEnd = Math.min(i0 + B, N) - 1;
      snap({
        kind: "outer", i0: i0,
        qRows: [i0, iEnd],
        text: "New Q block: tokens " + i0 + "–" + iEnd + " ask their questions. We'll sweep the K/V blocks left to right and never touch this block's giant row again after the sweep."
      });

      for (let j0 = 0; j0 < N; j0 += B) {
        const jEnd = Math.min(j0 + B, N) - 1;
        const tileNo = (i0 / B) * Math.ceil(N / B) + (j0 / B) + 1;

        if (j0 > iEnd) {
          snap({
            kind: "skip", i0: i0, j0: j0, qRows: [i0, iEnd], kRows: [j0, jEnd],
            text: "Tile " + tileNo + ": every column (" + j0 + "–" + jEnd + ") is in the future for every row (" + i0 + "–" + iEnd + "). Causal mask says these scores are all −∞ → we skip the whole tile and never compute it. (Big chunk of the speed-up.)"
          });
          continue;
        }

        const tile = tileValues(i0, j0);
        snap({
          kind: "tile", i0: i0, j0: j0, tile: tile,
          qRows: [i0, iEnd], kRows: [j0, jEnd],
          text: "Compute this " + (iEnd - i0 + 1) + "×" + (jEnd - j0 + 1) + " score tile on the fast scratchpad: each cell = (row of Q) · (column of Kᵀ) ÷ √" + d + ". ✕ cells are future tokens — hidden, never computed."
        });

        // --- update running max (per row) ---
        const newM = m.slice(), f = new Array(N).fill(1), rowHadScore = new Array(N).fill(false);
        for (let i = i0; i <= iEnd; i++) {
          let rowMax = -Infinity;
          for (let c = 0; c < tile[i - i0].length; c++) {
            if (!tile[i - i0][c].masked && tile[i - i0][c].v > rowMax) rowMax = tile[i - i0][c].v;
          }
          if (rowMax === -Infinity) continue; // whole row masked in this tile
          rowHadScore[i] = true;
          const old = m[i];
          const nm = Math.max(old, rowMax);
          f[i] = old === -Infinity ? 0 : Math.exp(old - nm);
          newM[i] = nm;
        }
        const grew = [], adopted = [];
        for (let i = i0; i <= iEnd; i++) {
          if (!rowHadScore[i]) continue;
          if (m[i] === -Infinity) adopted.push("t" + i);
          else if (f[i] > 0 && f[i] < 1) grew.push("t" + i);
        }
        snap({
          kind: "max", i0: i0, j0: j0, tile: tile, newM: newM, factor: f, rowHadScore: rowHadScore,
          qRows: [i0, iEnd], kRows: [j0, jEnd],
          text: (adopted.length ? adopted.join(", ") + " " + (adopted.length > 1 ? "see" : "sees") + " scores for the first time — adopt" + (adopted.length > 1 ? "" : "s") + " this tile's row-max (the amber → on the notepad). " : "")
            + (grew.length ? "Rows " + grew.join(", ") + " found a score BIGGER than their old max: every term stored so far is exactly e^(old − new) too big — the shrink factors sit on the notepad."
            : (!adopted.length ? "Nobody's max grew in this tile (f = 1 — nothing to fix)." : ""))
        });
        for (let i = i0; i <= iEnd; i++) if (rowHadScore[i]) m[i] = newM[i];

        // --- rescale old piles by f ---
        const shrunkRows = [];
        for (let i = i0; i <= iEnd; i++) {
          if (!rowHadScore[i]) continue;
          if (f[i] !== 1) shrunkRows.push(i);
          l[i] = l[i] * f[i];
          for (let c = 0; c < d; c++) o[i][c] = o[i][c] * f[i];
        }
        const shrunkNames = shrunkRows.map(function (i) { return "t" + i; });
        snap({
          kind: "rescale", i0: i0, j0: j0, tile: tile, factor: f, shrunkRows: shrunkRows,
          qRows: [i0, iEnd], kRows: [j0, jEnd],
          text: shrunkNames.length
            ? "Rows " + shrunkNames.join(", ") + ": multiply BOTH old piles (ℓ and o) by their f, so every stored term is honest about the CURRENT max. Both piles always get the exact same factor — they move in lockstep."
            : "Nobody's max changed, so both piles stay exactly as they are (×1)."
        });

        // --- accumulate ℓ (weights e^(v − current m), reused below for o) ---
        const w = tile.map(function (row, ri) {
          const gi = i0 + ri;
          return row.map(function (cell) { return cell.masked ? 0 : Math.exp(cell.v - m[gi]); });
        });
        const addL = new Array(N).fill(0);
        for (let i = i0; i <= iEnd; i++) {
          if (!rowHadScore[i]) continue;
          let s = 0;
          for (let c = 0; c < tile[i - i0].length; c++) {
            if (tile[i - i0][c].masked) continue;
            const wt = Math.exp(tile[i - i0][c].v - m[i]);
            addL[i] += wt;
          }
          l[i] += addL[i];
        }
        snap({
          kind: "sum", i0: i0, j0: j0, tile: tile, addL: addL, weights: w,
          qRows: [i0, iEnd], kRows: [j0, jEnd],
          text: "Add this tile's weights e^(score − current max) into each row's weight pile ℓ. Click the tile to see those weights. Still no dividing — the final divisor isn't finished yet."
        });

        // --- accumulate o ---
        for (let ri = 0; ri < tile.length; ri++) {
          const gi = i0 + ri;
          if (!rowHadScore[gi]) continue;
          for (let c = 0; c < tile[ri].length; c++) {
            if (w[ri][c] === 0) continue;
            for (let c2 = 0; c2 < d; c2++) o[gi][c2] += w[ri][c] * V[j0 + c][c2];
          }
        }
        snap({
          kind: "out", i0: i0, j0: j0, tile: tile, weights: w,
          qRows: [i0, iEnd], kRows: [j0, jEnd],
          text: "Weighted content pile: each row of the tile picks V rows with UN-normalized weights (click tile: w·V), and the sums land in o. This is (e @ V) — the ÷ℓ is postponed to the very end."
        });
      }

      // finalize rows of this Q block
      for (let i = i0; i <= iEnd; i++) {
        out[i] = l[i] === 0 ? o[i].slice() : o[i].map(function (v) { return v / l[i]; });
      }
      snap({
        kind: "finalize", i0: i0, qRows: [i0, iEnd],
        text: "Inner sweep finished → NOW divide: o ÷ ℓ, one division per row. Output rows done (green). Same numbers the textbook would produce."
      });
    }

    snap({ kind: "done", text: "Every block done. The giant N×N matrix was never stored anywhere — only the current tile on the scratchpad. The 'compare' panel proves it matches the textbook exactly." });

    return { steps: steps, ref: attentionRef(Q, K, V) };
  }

  const API = {
    mulberry32: mulberry32, randMat: randMat, dot: dot, scores: scores,
    softmaxRow: softmaxRow, attentionRef: attentionRef, compileSteps: compileSteps,
  };
  if (typeof module !== "undefined" && module.exports) module.exports = API;
  else global.FA = API;
})(typeof window !== "undefined" ? window : globalThis);
