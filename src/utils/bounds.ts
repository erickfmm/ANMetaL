import { SeededRandom } from "./random";

export function clampPoint(x: number[], lo: number | number[], hi: number | number[]): number[] {
  const out = new Array<number>(x.length);
  const arrLo = Array.isArray(lo);
  const arrHi = Array.isArray(hi);
  for (let i = 0; i < x.length; i++) {
    const l = arrLo ? lo[i] : lo;
    const h = arrHi ? hi[i] : hi;
    const v = x[i];
    out[i] = v < l ? l : v > h ? h : v;
  }
  return out;
}

export function reflectPoint(x: number[], lo: number | number[], hi: number | number[]): number[] {
  const out = new Array<number>(x.length);
  const arrLo = Array.isArray(lo);
  const arrHi = Array.isArray(hi);
  for (let i = 0; i < x.length; i++) {
    const l = arrLo ? lo[i] : lo;
    const h = arrHi ? hi[i] : hi;
    let v = x[i];
    const span = h - l;
    if (span <= 0) {
      out[i] = l;
      continue;
    }
    let guard = 0;
    while ((v < l || v > h) && guard < 16) {
      if (v < l) v = 2 * l - v;
      if (v > h) v = 2 * h - v;
      guard++;
    }
    out[i] = v < l ? l : v > h ? h : v;
  }
  return out;
}

export function midpointRepair(
  x: number[],
  parent: number[],
  lo: number | number[],
  hi: number | number[]
): number[] {
  const out = new Array<number>(x.length);
  const arrLo = Array.isArray(lo);
  const arrHi = Array.isArray(hi);
  for (let i = 0; i < x.length; i++) {
    const l = arrLo ? lo[i] : lo;
    const h = arrHi ? hi[i] : hi;
    const v = x[i];
    if (v < l) {
      out[i] = 0.5 * (l + parent[i]);
    } else if (v > h) {
      out[i] = 0.5 * (h + parent[i]);
    } else {
      out[i] = v;
    }
  }
  return out;
}

export function resampleOutOfBounds(
  rng: SeededRandom,
  x: number[],
  lo: number | number[],
  hi: number | number[]
): number[] {
  const out = new Array<number>(x.length);
  const arrLo = Array.isArray(lo);
  const arrHi = Array.isArray(hi);
  for (let i = 0; i < x.length; i++) {
    const l = arrLo ? lo[i] : lo;
    const h = arrHi ? hi[i] : hi;
    const v = x[i];
    out[i] = v < l || v > h ? rng.nextFloat(l, h) : v;
  }
  return out;
}

export function isInsideBounds(x: number[], lo: number | number[], hi: number | number[]): boolean {
  const arrLo = Array.isArray(lo);
  const arrHi = Array.isArray(hi);
  for (let i = 0; i < x.length; i++) {
    const l = arrLo ? lo[i] : lo;
    const h = arrHi ? hi[i] : hi;
    if (x[i] < l || x[i] > h) return false;
  }
  return true;
}

export function penalizedFitness(
  f: (p: number[]) => number | false,
  x: number[],
  lo: number | number[],
  hi: number | number[],
  alpha: number = 1e3,
  toMax: boolean = false
): number {
  const clamped = clampPoint(x, lo, hi);
  const base = f(clamped);
  if (base === false || !Number.isFinite(base)) {
    return toMax ? -Infinity : Infinity;
  }
  let sqDist = 0;
  for (let i = 0; i < x.length; i++) {
    const diff = x[i] - clamped[i];
    sqDist += diff * diff;
  }
  const penalty = alpha * sqDist;
  return toMax ? base - penalty : base + penalty;
}
