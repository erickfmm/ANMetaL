import { CanonicalMetaheuristic, CanonicalOptions } from "../../../core/IMetaheuristic";
import { SolutionBasic } from "../../../core/ISolution";
import type { MetaheuristicPluginImpl } from "../../../core/types";
import { clampPoint } from "../../../utils/bounds";
import { blxAlpha } from "../../../utils/crossover";
import { hookeJeeves } from "../../../utils/localSearch";
import { distanceSquared } from "../../../utils/pointsUtils";
import { latinHypercube } from "../../../utils/samplers";

const VALID_COMBINATIONS = new Set(["linear3", "blx"]);

export interface ScatterOptions extends CanonicalOptions {
  b1?: number;
  b2?: number;
  combination?: string;
  lsMaxEvals?: number;
}

export class ScatterSearch extends CanonicalMetaheuristic<ScatterOptions> {
  private _b1: number = 5;
  private _b2: number = 5;
  private _combination: string = "linear3";
  private _lsMaxEvals: number = 20;
  private _triedPairs: Set<string> = new Set();
  private _ids: number[] = [];
  private _nextId: number = 1;

  protected setup(opts: ScatterOptions): void {
    const pop = this._population ?? 10;
    if (pop < 4) {
      throw new Error(`scatter requires population >= 4 (got ${pop})`);
    }
    this._combination = String(opts.combination ?? "linear3");
    if (!VALID_COMBINATIONS.has(this._combination)) {
      throw new Error(
        `Unknown scatter combination "${this._combination}". Expected linear3 or blx.`
      );
    }
    this._lsMaxEvals = Math.max(0, Math.floor(Number(opts.lsMaxEvals ?? 20)));
    const reqB1 = Math.max(1, Math.floor(Number(opts.b1 ?? 5)));
    const reqB2 = Math.max(1, Math.floor(Number(opts.b2 ?? 5)));
    if (reqB1 + reqB2 <= pop) {
      this._b1 = reqB1;
      this._b2 = reqB2;
    } else {
      this._b1 = Math.max(2, Math.floor(pop / 2));
      this._b2 = Math.max(2, pop - this._b1);
    }
    this._population = this._b1 + this._b2;
    this._triedPairs = new Set();
    this._nextId = 1;
  }

  private _improve(pt: number[], fit: number): SolutionBasic {
    if (this._lsMaxEvals <= 0 || this.budgetExhausted()) {
      return new SolutionBasic(pt, fit);
    }
    const step0 = 0.05 * this._width;
    const minStep = 1e-7 * Math.max(1, this._width);
    const res = hookeJeeves(
      (x) => this.evaluate(x),
      pt,
      step0,
      minStep,
      this._min,
      this._max,
      this._lsMaxEvals,
      this._toMax,
      0.5,
      fit
    );
    return new SolutionBasic(res.point, res.fitness);
  }

  private _buildRefSet(pool: SolutionBasic[]): void {
    const sorted = [...pool].sort((a, b) =>
      this._toMax ? b.fitness - a.fitness : a.fitness - b.fitness
    );
    const ref: SolutionBasic[] = sorted.slice(0, this._b1);
    const remaining = sorted.slice(this._b1);

    while (ref.length < this._b1 + this._b2 && remaining.length > 0) {
      let bestIdx = 0;
      let maxMinDist = -1;
      for (let i = 0; i < remaining.length; i++) {
        let minDist = Infinity;
        for (const r of ref) {
          const d = distanceSquared(remaining[i].point, r.point);
          if (d < minDist) minDist = d;
        }
        if (minDist > maxMinDist) {
          maxMinDist = minDist;
          bestIdx = i;
        }
      }
      ref.push(remaining.splice(bestIdx, 1)[0]);
    }
    this._group = ref;
    this._ids = ref.map(() => this._nextId++);
    this._triedPairs.clear();
  }

  initializePopulation(): void {
    const poolSize = Math.max(20, (this._b1 + this._b2) * 3);
    const lhs = latinHypercube(this._rng, poolSize, this._min, this._max, this._ndims);
    const pool: SolutionBasic[] = [];
    for (const pt of lhs) {
      const fit = this.evaluate(pt);
      const improved = this._improve(pt, fit);
      pool.push(improved);
      this.updateBest(improved.point, improved.fitness);
    }
    this._buildRefSet(pool);
  }

  protected iterate(): void {
    const refSize = this._group.length;
    const candidates: SolutionBasic[] = [];
    let anyNewPair = false;

    for (let i = 0; i < refSize; i++) {
      for (let j = i + 1; j < refSize; j++) {
        if (this.budgetExhausted()) break;
        const idA = Math.min(this._ids[i], this._ids[j]);
        const idB = Math.max(this._ids[i], this._ids[j]);
        const key = `${idA}:${idB}`;
        if (this._triedPairs.has(key)) continue;
        this._triedPairs.add(key);
        anyNewPair = true;

        const xi = this._group[i].point;
        const xj = this._group[j].point;
        const rawChildren: number[][] = [];
        if (this._combination === "linear3") {
          rawChildren.push(
            xi.map((v, d) => 0.5 * v + 0.5 * xj[d]),
            xi.map((v, d) => 1.5 * v - 0.5 * xj[d]),
            xi.map((v, d) => -0.5 * v + 1.5 * xj[d])
          );
        } else {
          const [c1, c2] = blxAlpha(this._rng, xi, xj, this._min, this._max, 0.5);
          rawChildren.push(c1, c2);
        }

        for (const raw of rawChildren) {
          if (this.budgetExhausted()) break;
          const clamped = clampPoint(raw, this._min, this._max);
          const fit = this.evaluate(clamped);
          const improved = this._improve(clamped, fit);
          this.updateBest(improved.point, improved.fitness);
          candidates.push(improved);
        }
      }
      if (this.budgetExhausted()) break;
    }

    if (!anyNewPair) {
      // Refresh diversity half while keeping top b1 quality solutions
      const quality = this._group.slice(0, this._b1);
      const fresh = latinHypercube(this._rng, this._b2 * 3, this._min, this._max, this._ndims);
      const pool: SolutionBasic[] = [...quality];
      for (const pt of fresh) {
        if (this.budgetExhausted()) break;
        const fit = this.evaluate(pt);
        const improved = this._improve(pt, fit);
        pool.push(improved);
        this.updateBest(improved.point, improved.fitness);
      }
      this._buildRefSet(pool);
      return;
    }

    if (candidates.length > 0) {
      // Static update of quality tier with new candidates
      const all = [...this._group, ...candidates].sort((a, b) =>
        this._toMax ? b.fitness - a.fitness : a.fitness - b.fitness
      );
      const nextQuality = all.slice(0, this._b1);
      const existingSet = new Set(this._group);
      for (let i = 0; i < this._b1; i++) {
        if (!existingSet.has(nextQuality[i])) {
          this._ids[i] = this._nextId++;
        }
        this._group[i] = nextQuality[i];
      }
    }
  }
}

const scatterPlugin: MetaheuristicPluginImpl = {
  create(problem) {
    const instance = new ScatterSearch(problem);
    return {
      run: (params = {}) => instance.run(params as ScatterOptions),
      runYielded: (params = {}) => instance.runYielded(params as ScatterOptions),
    };
  },
};

export default scatterPlugin;
