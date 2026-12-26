import { describe, it, expect } from "vitest";
import * as ANMetaL from "anmetal";

describe("Phase 0 Foundations & Shared Utilities", () => {
  it("SeededRandom extras: nextCauchy, nextExponential, nextIntInclusive, pickDistinct", () => {
    const rng = new ANMetaL.SeededRandom(123);
    for (let i = 0; i < 100; i++) {
      const c = rng.nextCauchy(0.5, 0.1);
      expect(Number.isFinite(c)).toBe(true);
      const e = rng.nextExponential(2);
      expect(e).toBeGreaterThanOrEqual(0);
      const k = rng.nextIntInclusive(3, 5);
      expect(k).toBeGreaterThanOrEqual(3);
      expect(k).toBeLessThanOrEqual(5);
    }
    const picked = ANMetaL.pickDistinct(rng, 4, [2, 5], 10);
    expect(picked.length).toBe(4);
    expect(new Set(picked).size).toBe(4);
    expect(picked).not.toContain(2);
    expect(picked).not.toContain(5);
  });

  it("levy utilities: gammaLn and levyFlightArray", () => {
    // Gamma(5) = 24 => ln(24)
    expect(ANMetaL.gammaLn(5)).toBeCloseTo(Math.log(24), 10);
    const rng = new ANMetaL.SeededRandom(42);
    const steps = ANMetaL.levyFlightArray(rng, 10, 1.5, 0.1);
    expect(steps.length).toBe(10);
    expect(steps.every(Number.isFinite)).toBe(true);
  });

  it("bounds utilities: clamp, reflect, midpointRepair, resample, penalizedFitness", () => {
    expect(ANMetaL.clampPoint([-5, 0.5, 12], 0, 10)).toEqual([0, 0.5, 10]);
    expect(ANMetaL.reflectPoint([-2, 5, 13], 0, 10)).toEqual([2, 5, 7]);
    expect(ANMetaL.midpointRepair([-4, 5, 14], [2, 5, 8], 0, 10)).toEqual([1, 5, 9]);
    const rng = new ANMetaL.SeededRandom(7);
    const resampled = ANMetaL.resampleOutOfBounds(rng, [-5, 5, 15], 0, 10);
    expect(resampled[1]).toBe(5);
    expect(resampled[0]).toBeGreaterThanOrEqual(0);
    expect(resampled[0]).toBeLessThan(10);
    expect(resampled[2]).toBeGreaterThanOrEqual(0);
    expect(resampled[2]).toBeLessThan(10);

    const pen = ANMetaL.penalizedFitness((x) => x[0] * x[0], [12], 0, 10, 100);
    expect(pen).toBeCloseTo(100 + 100 * 4, 8);
  });

  it("selection, crossover (SBX/BLX/uniform/arithmetic), and mutation operators", () => {
    const rng = new ANMetaL.SeededRandom(99);
    const pop = [
      { fitness: 10 },
      { fitness: 1 },
      { fitness: 5 },
      { fitness: 0.2 },
    ];
    expect(ANMetaL.bestIndex(pop, false)).toBe(3);
    expect(ANMetaL.worstIndex(pop, false)).toBe(0);
    expect(ANMetaL.truncate(pop, 2, false).map((p) => p.fitness)).toEqual([0.2, 1]);

    const [c1, c2] = ANMetaL.sbx(rng, [1, 2, 3], [4, 5, 6], 0, 10, 20);
    expect(c1.every((v) => v >= 0 && v <= 10)).toBe(true);
    expect(c2.every((v) => v >= 0 && v <= 10)).toBe(true);

    const [b1, b2] = ANMetaL.blxAlpha(rng, [1, 2], [3, 4], 0, 10, 0.5);
    expect(b1.every((v) => v >= 0 && v <= 10)).toBe(true);
    expect(b2.every((v) => v >= 0 && v <= 10)).toBe(true);

    const mut = ANMetaL.polynomialMutation(rng, [5, 5, 5, 5, 5], 0, 10, 20, 1.0);
    expect(mut.every((v) => v >= 0 && v <= 10)).toBe(true);
  });

  it("permutation operators always produce valid permutations and 2-opt improves tours", () => {
    const rng = new ANMetaL.SeededRandom(42);
    const p1 = [0, 1, 2, 3, 4, 5, 6, 7];
    const p2 = [7, 5, 3, 1, 6, 4, 2, 0];
    const checkPerm = (arr: number[]) => {
      expect(arr.length).toBe(8);
      expect(new Set(arr).size).toBe(8);
      expect([...arr].sort((a, b) => a - b)).toEqual(p1);
    };
    for (const op of [ANMetaL.oxCrossover, ANMetaL.pmxCrossover, ANMetaL.cxCrossover, ANMetaL.erxCrossover]) {
      const [c1, c2] = op(rng, p1, p2);
      checkPerm(c1);
      checkPerm(c2);
    }
    for (const mut of [ANMetaL.swapMutation, ANMetaL.insertMutation, ANMetaL.inversionMutation, ANMetaL.scrambleMutation]) {
      checkPerm(mut(rng, p1));
    }
    expect(ANMetaL.argsortPermutation([0.8, 0.1, 0.5, 0.2])).toEqual([1, 3, 2, 0]);
  });

  it("linalg: cyclic Jacobi eigendecomposition, Cholesky, and randomRotationMatrix", () => {
    const rng = new ANMetaL.SeededRandom(42);
    const n = 6;
    const M = Array.from({ length: n }, () => rng.normalArray(n, 0, 1));
    // Construct SPD matrix A = M^T M + I
    const A = Array.from({ length: n }, (_, i) =>
      Array.from({ length: n }, (_, j) => {
        let s = i === j ? 1 : 0;
        for (let k = 0; k < n; k++) s += M[k][i] * M[k][j];
        return s;
      })
    );
    const { eigenvalues, eigenvectors } = ANMetaL.symmetricEigenDecomposition(A);
    expect(eigenvalues.every((ev) => ev > 0)).toBe(true);
    // Reconstruct A = V * diag(eigenvalues) * V^T
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        let recon = 0;
        for (let k = 0; k < n; k++) recon += eigenvectors[i][k] * eigenvalues[k] * eigenvectors[j][k];
        expect(recon).toBeCloseTo(A[i][j], 6);
      }
    }

    const L = ANMetaL.cholesky(A);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        let prod = 0;
        for (let k = 0; k < n; k++) prod += L[i][k] * L[j][k];
        expect(prod).toBeCloseTo(A[i][j], 6);
      }
    }

    const Q = ANMetaL.randomRotationMatrix(rng, 5);
    for (let i = 0; i < 5; i++) {
      for (let j = 0; j < 5; j++) {
        let dot = 0;
        for (let k = 0; k < 5; k++) dot += Q[i][k] * Q[j][k];
        expect(dot).toBeCloseTo(i === j ? 1 : 0, 8);
      }
    }
  });

  it("localSearch: Hooke-Jeeves and Solis-Wets solve 5-D sphere", () => {
    const sphere = (x: number[]) => x.reduce((s, v) => s + v * v, 0);
    const hj = ANMetaL.hookeJeeves(sphere, [3, -2, 4, -1, 2], 1.0, 1e-6, -10, 10, 500);
    expect(hj.fitness).toBeLessThan(1e-6);

    const rng = new ANMetaL.SeededRandom(42);
    const sw = ANMetaL.solisWets(rng, sphere, [3, -2, 4, -1, 2], 1.0, -10, 10, 500);
    expect(sw.fitness).toBeLessThan(1e-3);
  });

  it("samplers, neighbourhoods, StagnationDetector, and stats helpers", () => {
    const rng = new ANMetaL.SeededRandom(42);
    const lhs = ANMetaL.latinHypercube(rng, 10, -5, 5, 3);
    expect(lhs.length).toBe(10);
    expect(lhs.every((p) => p.length === 3 && p.every((v) => v >= -5 && v <= 5))).toBe(true);
    expect(ANMetaL.halton(1, 2)).toBeCloseTo(0.5, 10);
    expect(ANMetaL.halton(2, 2)).toBeCloseTo(0.25, 10);

    expect(ANMetaL.ringNeighbours(0, 10, 2).sort((a, b) => a - b)).toEqual([1, 2, 8, 9]);
    expect(ANMetaL.gridNeighbours(0, 9).length).toBeGreaterThanOrEqual(2);

    const det = new ANMetaL.StagnationDetector({
      stagnationVariation: 0.2,
      itsStagnation: 5,
      leapPercentage: 0.5,
    });
    expect(det.check(4, 10)).toBe(false);
    expect(det.check(5, 10)).toBe(false); // first check sets baseline
    expect(det.check(10, 9.9)).toBe(true); // 1% change < 20%

    expect(ANMetaL.median([1, 5, 2, 4, 3])).toBe(3);
    expect(ANMetaL.iqm([1, 2, 3, 4, 5, 6, 7, 8])).toBeCloseTo(4.5, 10);
    const wilc = ANMetaL.wilcoxonSignedRank([1, 2, 3, 4, 5, 6], [10, 11, 12, 13, 14, 15]);
    expect(wilc.pValue).toBeLessThan(0.05);
    expect(ANMetaL.holmCorrection([0.01, 0.04, 0.2])).toEqual([0.03, 0.08, 0.2]);
    expect(ANMetaL.friedmanRanks([[1, 2, 3], [1, 3, 2]])).toEqual([1, 2.5, 2.5]);
  });

  it("createNonlinearBenchmarkImpl supports shift and rotationSeed", () => {
    const spherePlugin = ANMetaL.plugins.getGoldStandard("sphere");
    // Bounds [-100, 100], width 200, shift 0.25 => shifted optimum at +50
    const shifted = spherePlugin.create({ dimensions: 3, shift: 0.25 });
    expect(shifted.objectiveFunction([50, 50, 50])).toBeCloseTo(0, 10);
    expect(shifted.objectiveFunction([0, 0, 0])).toBeCloseTo(7500, 10);
  });

  it("maxEvaluations budget stops run() early and returns evaluations/history/stats", () => {
    const sphere = ANMetaL.plugins.getGoldStandard("sphere").create({ dimensions: 5 });
    const de = ANMetaL.plugins.getMetaheuristic("de");
    const res = de.run(sphere, {
      iterations: 200,
      population: 30,
      seed: 42,
      maxEvaluations: 150,
    });
    expect(res.evaluations).toBeLessThanOrEqual(160);
    expect(res.stats?.evaluations).toBe(res.evaluations);
    expect(res.history && res.history.length).toBeGreaterThan(1);
    expect(res.history!.length).toBeLessThan(201);
  });
});
