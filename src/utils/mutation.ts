import { SeededRandom } from "./random";
import { clampPoint } from "./bounds";

/** Polynomial mutation (Deb & Goyal 1996 / Deb & Beyer 2001). */
export function polynomialMutation(
  rng: SeededRandom,
  x: number[],
  lo: number,
  hi: number,
  etaM: number = 20,
  pm?: number
): number[] {
  const n = x.length;
  const prob = pm && pm > 0 ? pm : 1 / n;
  const out = [...x];
  const span = hi - lo;
  if (span <= 0) return out;

  for (let j = 0; j < n; j++) {
    if (rng.next() < prob) {
      const u = rng.next();
      if (u < 0.5) {
        const delta = Math.pow(2 * u, 1 / (etaM + 1)) - 1;
        out[j] = out[j] + delta * (out[j] - lo);
      } else {
        const delta = 1 - Math.pow(2 * (1 - u), 1 / (etaM + 1));
        out[j] = out[j] + delta * (hi - out[j]);
      }
      if (out[j] < lo) out[j] = lo;
      if (out[j] > hi) out[j] = hi;
    }
  }
  return out;
}

export function gaussianMutation(
  rng: SeededRandom,
  x: number[],
  sigma: number | number[]
): number[] {
  const out = new Array<number>(x.length);
  const isArr = Array.isArray(sigma);
  for (let j = 0; j < x.length; j++) {
    out[j] = x[j] + rng.normal(0, isArr ? sigma[j] : sigma);
  }
  return out;
}

export function cauchyMutation(
  rng: SeededRandom,
  x: number[],
  scale: number | number[]
): number[] {
  const out = new Array<number>(x.length);
  const isArr = Array.isArray(scale);
  for (let j = 0; j < x.length; j++) {
    out[j] = x[j] + rng.nextCauchy(0, isArr ? scale[j] : scale);
  }
  return out;
}

export function nonUniformMutation(
  rng: SeededRandom,
  x: number[],
  lo: number,
  hi: number,
  pm: number,
  t: number,
  T: number,
  b: number = 5
): number[] {
  const out = [...x];
  const progress = Math.pow(Math.max(0, 1 - t / Math.max(1, T)), b);
  for (let j = 0; j < out.length; j++) {
    if (rng.next() < pm) {
      const r = rng.next();
      const factor = 1 - Math.pow(r, progress);
      if (rng.next() < 0.5) {
        out[j] = out[j] + (hi - out[j]) * factor;
      } else {
        out[j] = out[j] - (out[j] - lo) * factor;
      }
    }
  }
  return clampPoint(out, lo, hi);
}
