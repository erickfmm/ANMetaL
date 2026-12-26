import { CanonicalMetaheuristic, CanonicalOptions } from "../../../core/IMetaheuristic";
import { SolutionBasic } from "../../../core/ISolution";
import type { MetaheuristicPluginImpl } from "../../../core/types";
import { clampPoint } from "../../../utils/bounds";
import { levyFlightArray } from "../../../utils/levy";

export interface HHOOptions extends CanonicalOptions {
  levyBeta?: number;
  levyScale?: number;
}

export class HarrisHawksOptimization extends CanonicalMetaheuristic<HHOOptions> {
  private _levyBeta: number = 1.5;
  private _levyScale: number = 0.1;

  protected setup(opts: HHOOptions): void {
    if ((this._population ?? 0) < 2) {
      throw new Error(`hho requires population >= 2 (got ${this._population})`);
    }
    this._levyBeta = Number(opts.levyBeta ?? 1.5);
    this._levyScale = Number(opts.levyScale ?? 0.1);
  }

  protected iterate(t: number): void {
    const N = this._group.length;
    const n = this._ndims;
    const T = Math.max(1, this._iterations!);
    const rabbit = [...this._best!.point];

    const mean = new Array<number>(n).fill(0);
    for (const s of this._group) {
      for (let j = 0; j < n; j++) mean[j] += s.point[j];
    }
    for (let j = 0; j < n; j++) mean[j] /= N;

    const E1 = 2 * (1 - (t - 1) / T);
    const snapshot = this._group.map((s) => [...s.point]);

    for (let i = 0; i < N; i++) {
      if (this.budgetExhausted()) break;
      const xi = snapshot[i];
      const curFit = this._group[i].fitness;
      const E0 = 2 * this._rng.next() - 1;
      const E = E1 * E0;
      const absE = Math.abs(E);

      if (absE >= 1) {
        // Exploration
        const q = this._rng.next();
        const cand = new Array<number>(n);
        if (q >= 0.5) {
          const randHawk = snapshot[this._rng.nextInt(0, N)];
          const r1 = this._rng.next();
          const r2 = this._rng.next();
          for (let j = 0; j < n; j++) {
            cand[j] = randHawk[j] - r1 * Math.abs(randHawk[j] - 2 * r2 * xi[j]);
          }
        } else {
          const r3 = this._rng.next();
          const r4 = this._rng.next();
          for (let j = 0; j < n; j++) {
            cand[j] = rabbit[j] - mean[j] - r3 * (this._min + r4 * (this._max - this._min));
          }
        }
        const clamped = clampPoint(cand, this._min, this._max);
        const fit = this.evaluate(clamped);
        this._group[i] = new SolutionBasic(clamped, fit);
      } else {
        const r = this._rng.next();
        const J = 2 * (1 - this._rng.next());
        if (r >= 0.5 && absE >= 0.5) {
          // Soft besiege
          const cand = xi.map((v, j) => rabbit[j] - v - E * Math.abs(J * rabbit[j] - v));
          const clamped = clampPoint(cand, this._min, this._max);
          const fit = this.evaluate(clamped);
          this._group[i] = new SolutionBasic(clamped, fit);
        } else if (r >= 0.5 && absE < 0.5) {
          // Hard besiege
          const cand = xi.map((v, j) => rabbit[j] - E * Math.abs(rabbit[j] - v));
          const clamped = clampPoint(cand, this._min, this._max);
          const fit = this.evaluate(clamped);
          this._group[i] = new SolutionBasic(clamped, fit);
        } else {
          // Rapid dives (soft or hard besiege)
          const refVec = absE >= 0.5 ? xi : mean;
          const Y = clampPoint(
            refVec.map((v, j) => rabbit[j] - E * Math.abs(J * rabbit[j] - v)),
            this._min,
            this._max
          );
          const fY = this.evaluate(Y);
          if (this.isBetter(fY, curFit)) {
            this._group[i] = new SolutionBasic(Y, fY);
          } else if (!this.budgetExhausted()) {
            const levy = levyFlightArray(this._rng, n, this._levyBeta, this._levyScale * this._width);
            const Z = clampPoint(
              Y.map((yv, j) => yv + this._rng.next() * levy[j]),
              this._min,
              this._max
            );
            const fZ = this.evaluate(Z);
            if (this.isBetter(fZ, curFit)) {
              this._group[i] = new SolutionBasic(Z, fZ);
            }
          }
        }
      }
    }
  }
}

const hhoPlugin: MetaheuristicPluginImpl = {
  create(problem) {
    const instance = new HarrisHawksOptimization(problem);
    return {
      run: (params = {}) => instance.run(params as HHOOptions),
      runYielded: (params = {}) => instance.runYielded(params as HHOOptions),
    };
  },
};

export default hhoPlugin;
