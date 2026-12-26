import { SeededRandom } from "./random";
import { clampPoint } from "./bounds";

/**
 * Simulated Binary Crossover (Deb & Agrawal 1995 / Deb & Beyer 2001).
 */
export function sbx(
  rng: SeededRandom,
  p1: number[],
  p2: number[],
  lo: number,
  hi: number,
  etaC: number = 20,
  swapProb: number = 0.5
): [number[], number[]] {
  const n = p1.length;
  const c1 = new Array<number>(n);
  const c2 = new Array<number>(n);

  for (let j = 0; j < n; j++) {
    const a = p1[j];
    const b = p2[j];
    if (rng.next() < 0.5 && Math.abs(a - b) > 1e-12) {
      let x1 = a;
      let x2 = b;
      let accepted = false;
      for (let attempt = 0; attempt < 10; attempt++) {
        const u = rng.next();
        const beta =
          u <= 0.5
            ? Math.pow(2 * u, 1 / (etaC + 1))
            : Math.pow(1 / (2 * Math.max(1 - u, 1e-15)), 1 / (etaC + 1));
        x1 = 0.5 * ((1 + beta) * a + (1 - beta) * b);
        x2 = 0.5 * ((1 - beta) * a + (1 + beta) * b);
        if (x1 >= lo && x1 <= hi && x2 >= lo && x2 <= hi) {
          accepted = true;
          break;
        }
      }
      if (!accepted) {
        x1 = Math.max(lo, Math.min(hi, x1));
        x2 = Math.max(lo, Math.min(hi, x2));
      }
      if (rng.next() < swapProb) {
        c1[j] = x2;
        c2[j] = x1;
      } else {
        c1[j] = x1;
        c2[j] = x2;
      }
    } else if (rng.next() < swapProb) {
      c1[j] = b;
      c2[j] = a;
    } else {
      c1[j] = a;
      c2[j] = b;
    }
  }
  return [c1, c2];
}

/** BLX-alpha crossover (Eshelman & Schaffer 1993). */
export function blxAlpha(
  rng: SeededRandom,
  p1: number[],
  p2: number[],
  lo: number,
  hi: number,
  alpha: number = 0.5
): [number[], number[]] {
  const n = p1.length;
  const c1 = new Array<number>(n);
  const c2 = new Array<number>(n);
  for (let j = 0; j < n; j++) {
    const mn = Math.min(p1[j], p2[j]);
    const mx = Math.max(p1[j], p2[j]);
    const d = mx - mn;
    const minVal = mn - alpha * d;
    const maxVal = mx + alpha * d;
    c1[j] = rng.nextFloat(minVal, maxVal);
    c2[j] = rng.nextFloat(minVal, maxVal);
  }
  return [clampPoint(c1, lo, hi), clampPoint(c2, lo, hi)];
}

export function uniformCrossover(
  rng: SeededRandom,
  p1: number[],
  p2: number[]
): [number[], number[]] {
  const n = p1.length;
  const c1 = new Array<number>(n);
  const c2 = new Array<number>(n);
  for (let j = 0; j < n; j++) {
    if (rng.next() < 0.5) {
      c1[j] = p1[j];
      c2[j] = p2[j];
    } else {
      c1[j] = p2[j];
      c2[j] = p1[j];
    }
  }
  return [c1, c2];
}

export function arithmeticCrossover(
  rng: SeededRandom,
  p1: number[],
  p2: number[],
  lo: number,
  hi: number
): [number[], number[]] {
  const n = p1.length;
  const c1 = new Array<number>(n);
  const c2 = new Array<number>(n);
  for (let j = 0; j < n; j++) {
    const lambda = rng.next();
    c1[j] = lambda * p1[j] + (1 - lambda) * p2[j];
    c2[j] = (1 - lambda) * p1[j] + lambda * p2[j];
  }
  return [clampPoint(c1, lo, hi), clampPoint(c2, lo, hi)];
}
