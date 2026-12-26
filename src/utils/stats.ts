export function median(values: number[]): number {
  if (values.length === 0) return NaN;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1 ? sorted[mid] : 0.5 * (sorted[mid - 1] + sorted[mid]);
}

export function quantile(values: number[], q: number): number {
  if (values.length === 0) return NaN;
  const sorted = [...values].sort((a, b) => a - b);
  const pos = (sorted.length - 1) * q;
  const base = Math.floor(pos);
  const rest = pos - base;
  if (base + 1 < sorted.length) {
    return sorted[base] + rest * (sorted[base + 1] - sorted[base]);
  }
  return sorted[base];
}

export function iqr(values: number[]): number {
  return quantile(values, 0.75) - quantile(values, 0.25);
}

/** Interquartile mean (Agarwal et al. 2021): mean of the middle 50% of values. */
export function iqm(values: number[]): number {
  if (values.length === 0) return NaN;
  const sorted = [...values].sort((a, b) => a - b);
  const n = sorted.length;
  const lo = Math.floor(n * 0.25);
  const hi = Math.ceil(n * 0.75);
  const slice = sorted.slice(lo, Math.max(lo + 1, hi));
  return slice.reduce((acc, v) => acc + v, 0) / slice.length;
}

function normalCdf(z: number): number {
  // Abramowitz & Stegun approximation for erf
  const x = z / Math.SQRT2;
  const sign = x >= 0 ? 1 : -1;
  const ax = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * ax);
  const y =
    1 -
    (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t +
      0.254829592) *
      t) *
      Math.exp(-ax * ax);
  return 0.5 * (1 + sign * y);
}

export interface WilcoxonResult {
  statistic: number;
  z: number;
  pValue: number;
  nNonZero: number;
}

/**
 * Two-sided Wilcoxon signed-rank test (normal approximation with continuity correction).
 */
export function wilcoxonSignedRank(a: number[], b: number[]): WilcoxonResult {
  if (a.length !== b.length) {
    throw new Error("Wilcoxon signed-rank test requires equal-length paired samples");
  }
  const diffs: { diff: number; abs: number }[] = [];
  for (let i = 0; i < a.length; i++) {
    const d = a[i] - b[i];
    if (Math.abs(d) > 1e-15) diffs.push({ diff: d, abs: Math.abs(d) });
  }
  const n = diffs.length;
  if (n === 0) {
    return { statistic: 0, z: 0, pValue: 1, nNonZero: 0 };
  }
  diffs.sort((x, y) => x.abs - y.abs);
  const ranks = new Array<number>(n);
  let i = 0;
  while (i < n) {
    let j = i;
    while (j + 1 < n && Math.abs(diffs[j + 1].abs - diffs[i].abs) <= 1e-15) j++;
    const avgRank = 0.5 * (i + j) + 1;
    for (let k = i; k <= j; k++) ranks[k] = avgRank;
    i = j + 1;
  }
  let wPlus = 0;
  let wMinus = 0;
  for (let k = 0; k < n; k++) {
    if (diffs[k].diff > 0) wPlus += ranks[k];
    else wMinus += ranks[k];
  }
  const stat = Math.min(wPlus, wMinus);
  const meanW = (n * (n + 1)) / 4;
  const stdW = Math.sqrt((n * (n + 1) * (2 * n + 1)) / 24);
  const z = stdW > 0 ? (Math.abs(stat - meanW) - 0.5) / stdW : 0;
  const pValue = Math.min(1, Math.max(0, 2 * (1 - normalCdf(Math.abs(z)))));
  return { statistic: stat, z, pValue, nNonZero: n };
}

/** Holm-Bonferroni step-down p-value adjustment. */
export function holmCorrection(pValues: number[]): number[] {
  const m = pValues.length;
  const order = Array.from({ length: m }, (_, i) => i).sort((a, b) => pValues[a] - pValues[b]);
  const adjusted = new Array<number>(m);
  let runningMax = 0;
  for (let rank = 0; rank < m; rank++) {
    const idx = order[rank];
    const adj = Math.min(1, pValues[idx] * (m - rank));
    runningMax = Math.max(runningMax, adj);
    adjusted[idx] = runningMax;
  }
  return adjusted;
}

/**
 * Average Friedman ranks across problems: `scores[problemIdx][algoIdx]` (lower is better unless `toMax`).
 */
export function friedmanRanks(scores: number[][], toMax: boolean = false): number[] {
  if (scores.length === 0) return [];
  const k = scores[0].length;
  const totals = new Array<number>(k).fill(0);
  for (const row of scores) {
    const order = Array.from({ length: k }, (_, i) => i).sort((a, b) =>
      toMax ? row[b] - row[a] : row[a] - row[b]
    );
    let i = 0;
    while (i < k) {
      let j = i;
      while (j + 1 < k && Math.abs(row[order[j + 1]] - row[order[i]]) <= 1e-12) j++;
      const avgRank = 0.5 * (i + j) + 1;
      for (let t = i; t <= j; t++) totals[order[t]] += avgRank;
      i = j + 1;
    }
  }
  return totals.map((s) => s / scores.length);
}
