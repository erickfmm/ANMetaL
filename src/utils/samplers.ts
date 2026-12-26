import { SeededRandom } from "./random";

/**
 * Latin Hypercube Sampling (McKay, Beckman & Conover 1979) of `n` points in [lo, hi]^dim.
 */
export function latinHypercube(
  rng: SeededRandom,
  n: number,
  lo: number,
  hi: number,
  dim: number
): number[][] {
  if (n <= 0 || dim <= 0) return [];
  const points: number[][] = Array.from({ length: n }, () => new Array<number>(dim));
  const span = hi - lo;

  for (let d = 0; d < dim; d++) {
    const strata = Array.from({ length: n }, (_, i) => i);
    rng.shuffle(strata);
    for (let i = 0; i < n; i++) {
      points[i][d] = lo + ((strata[i] + rng.next()) / n) * span;
    }
  }
  return points;
}

/**
 * Halton low-discrepancy sequence value for 1-based `index` and prime `base`.
 */
export function halton(index: number, base: number): number {
  let result = 0;
  let f = 1;
  let i = index;
  while (i > 0) {
    f /= base;
    result += f * (i % base);
    i = Math.floor(i / base);
  }
  return result;
}
