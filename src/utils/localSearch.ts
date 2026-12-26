import { SeededRandom } from "./random";
import { clampPoint, penalizedFitness } from "./bounds";

export interface LocalSearchResult {
  point: number[];
  fitness: number;
  evaluations: number;
}

function isBetterVal(a: number, b: number, toMax: boolean): boolean {
  return toMax ? a > b : a < b;
}

/**
 * Hooke-Jeeves pattern search (1961) bounded to [lo, hi]^n.
 */
export function hookeJeeves(
  f: (x: number[]) => number,
  x0: number[],
  step: number,
  minStep: number,
  lo: number,
  hi: number,
  maxEvals: number = 200,
  toMax: boolean = false,
  shrink: number = 0.5,
  initialFitness?: number
): LocalSearchResult {
  let evals = 0;
  const evalFn = (pt: number[]): number => {
    evals++;
    return f(pt);
  };

  let base = clampPoint(x0, lo, hi);
  let baseFit = initialFitness !== undefined ? initialFitness : evalFn(base);
  let delta = Math.max(step, minStep);
  const n = base.length;

  const explore = (start: number[], startFit: number): [number[], number] => {
    const curr = [...start];
    let currFit = startFit;
    for (let j = 0; j < n && evals < maxEvals; j++) {
      const orig = curr[j];
      const plus = Math.min(hi, orig + delta);
      if (plus !== orig && evals < maxEvals) {
        curr[j] = plus;
        const fPlus = evalFn(curr);
        if (isBetterVal(fPlus, currFit, toMax)) {
          currFit = fPlus;
          continue;
        }
      }
      const minus = Math.max(lo, orig - delta);
      if (minus !== orig && evals < maxEvals) {
        curr[j] = minus;
        const fMinus = evalFn(curr);
        if (isBetterVal(fMinus, currFit, toMax)) {
          currFit = fMinus;
          continue;
        }
      }
      curr[j] = orig;
    }
    return [curr, currFit];
  };

  while (evals < maxEvals && delta >= minStep) {
    const [nextPt, nextFit] = explore(base, baseFit);
    if (isBetterVal(nextFit, baseFit, toMax)) {
      let prevBase = base;
      base = nextPt;
      baseFit = nextFit;

      while (evals < maxEvals) {
        const pattern = new Array<number>(n);
        for (let j = 0; j < n; j++) {
          pattern[j] = Math.max(lo, Math.min(hi, base[j] + (base[j] - prevBase[j])));
        }
        const patFit = evalFn(pattern);
        const [exPt, exFit] = explore(pattern, patFit);
        if (isBetterVal(exFit, baseFit, toMax)) {
          prevBase = base;
          base = exPt;
          baseFit = exFit;
        } else {
          break;
        }
      }
    } else {
      delta *= shrink;
    }
  }

  return { point: base, fitness: baseFit, evaluations: evals };
}

/**
 * Stochastic hill climbing with Gaussian perturbations.
 */
export function stochasticHillClimb(
  rng: SeededRandom,
  f: (x: number[]) => number,
  x0: number[],
  sigma: number,
  lo: number,
  hi: number,
  maxEvals: number = 100,
  toMax: boolean = false,
  initialFitness?: number
): LocalSearchResult {
  let evals = 0;
  let curr = clampPoint(x0, lo, hi);
  let currFit = initialFitness !== undefined ? initialFitness : (evals++, f(curr));
  const n = curr.length;

  while (evals < maxEvals) {
    const cand = new Array<number>(n);
    for (let j = 0; j < n; j++) {
      cand[j] = Math.max(lo, Math.min(hi, curr[j] + rng.normal(0, sigma)));
    }
    const fit = f(cand);
    evals++;
    if (isBetterVal(fit, currFit, toMax)) {
      curr = cand;
      currFit = fit;
    }
  }

  return { point: curr, fitness: currFit, evaluations: evals };
}

/**
 * Solis-Wets randomized local search (1981).
 */
export function solisWets(
  rng: SeededRandom,
  f: (x: number[]) => number,
  x0: number[],
  rho: number,
  lo: number,
  hi: number,
  maxEvals: number = 100,
  toMax: boolean = false,
  initialFitness?: number
): LocalSearchResult {
  let evals = 0;
  let x = clampPoint(x0, lo, hi);
  let fx = initialFitness !== undefined ? initialFitness : (evals++, f(x));
  const n = x.length;
  const bias = new Array<number>(n).fill(0);
  let step = rho;
  let numSuccess = 0;
  let numFail = 0;

  while (evals < maxEvals && step > 1e-12) {
    const diff = rng.normalArray(n, 0, step);
    const plus = clampPoint(
      x.map((v, j) => v + bias[j] + diff[j]),
      lo,
      hi
    );
    const fPlus = f(plus);
    evals++;
    if (isBetterVal(fPlus, fx, toMax)) {
      x = plus;
      fx = fPlus;
      for (let j = 0; j < n; j++) bias[j] = 0.2 * bias[j] + 0.4 * (bias[j] + diff[j]);
      numSuccess++;
      numFail = 0;
    } else if (evals < maxEvals) {
      const minus = clampPoint(
        x.map((v, j) => v - bias[j] - diff[j]),
        lo,
        hi
      );
      const fMinus = f(minus);
      evals++;
      if (isBetterVal(fMinus, fx, toMax)) {
        x = minus;
        fx = fMinus;
        for (let j = 0; j < n; j++) bias[j] = bias[j] - 0.4 * (bias[j] + diff[j]);
        numSuccess++;
        numFail = 0;
      } else {
        for (let j = 0; j < n; j++) bias[j] *= 0.5;
        numFail++;
        numSuccess = 0;
      }
    }
    if (numSuccess >= 5) {
      step *= 2;
      numSuccess = 0;
    } else if (numFail >= 3) {
      step *= 0.5;
      numFail = 0;
    }
  }
  return { point: x, fitness: fx, evaluations: evals };
}

export interface NelderMeadRunOptions {
  alpha?: number;
  gamma?: number;
  rho?: number;
  sigma?: number;
  initialStep?: number;
  lo: number;
  hi: number;
  toMax?: boolean;
}

/**
 * Standalone Nelder-Mead simplex run (1965).
 */
export function nelderMeadRun(
  f: (x: number[]) => number,
  x0: number[],
  opts: NelderMeadRunOptions,
  maxEvals: number = 200
): LocalSearchResult {
  const alpha = opts.alpha ?? 1;
  const gamma = opts.gamma ?? 2;
  const rho = opts.rho ?? 0.5;
  const sigma = opts.sigma ?? 0.5;
  const toMax = opts.toMax ?? false;
  const lo = opts.lo;
  const hi = opts.hi;
  const step = opts.initialStep ?? 0.05 * (hi - lo);
  const n = x0.length;

  let evals = 0;
  const evalPen = (pt: number[]): number => {
    evals++;
    return penalizedFitness(f, pt, lo, hi, 1e3, toMax);
  };

  const simplex: { point: number[]; fitness: number }[] = [];
  const base = clampPoint(x0, lo, hi);
  simplex.push({ point: base, fitness: evalPen(base) });
  for (let j = 0; j < n && evals < maxEvals; j++) {
    const v = [...base];
    v[j] = v[j] + step <= hi ? v[j] + step : Math.max(lo, v[j] - step);
    simplex.push({ point: v, fitness: evalPen(v) });
  }

  const sortSimplex = () => {
    simplex.sort((a, b) => (toMax ? b.fitness - a.fitness : a.fitness - b.fitness));
  };

  while (evals < maxEvals && simplex.length === n + 1) {
    sortSimplex();
    const best = simplex[0];
    const secondWorst = simplex[n - 1];
    const worst = simplex[n];

    const centroid = new Array<number>(n).fill(0);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) centroid[j] += simplex[i].point[j];
    }
    for (let j = 0; j < n; j++) centroid[j] /= n;

    const xr = centroid.map((c, j) => c + alpha * (c - worst.point[j]));
    const fr = evalPen(xr);

    if (isBetterVal(fr, best.fitness, toMax)) {
      if (evals < maxEvals) {
        const xe = centroid.map((c, j) => c + gamma * (xr[j] - c));
        const fe = evalPen(xe);
        simplex[n] = isBetterVal(fe, fr, toMax)
          ? { point: xe, fitness: fe }
          : { point: xr, fitness: fr };
      } else {
        simplex[n] = { point: xr, fitness: fr };
      }
    } else if (isBetterVal(fr, secondWorst.fitness, toMax)) {
      simplex[n] = { point: xr, fitness: fr };
    } else {
      const outside = isBetterVal(fr, worst.fitness, toMax);
      const xc = outside
        ? centroid.map((c, j) => c + rho * (xr[j] - c))
        : centroid.map((c, j) => c - rho * (c - worst.point[j]));
      if (evals < maxEvals) {
        const fc = evalPen(xc);
        const refFit = outside ? fr : worst.fitness;
        if (isBetterVal(fc, refFit, toMax)) {
          simplex[n] = { point: xc, fitness: fc };
          continue;
        }
      }
      for (let i = 1; i <= n && evals < maxEvals; i++) {
        const xs = best.point.map((b, j) => b + sigma * (simplex[i].point[j] - b));
        simplex[i] = { point: xs, fitness: evalPen(xs) };
      }
    }
  }

  sortSimplex();
  const bestPt = clampPoint(simplex[0].point, lo, hi);
  return { point: bestPt, fitness: f(bestPt), evaluations: evals + 1 };
}
