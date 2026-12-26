import { CanonicalMetaheuristic, CanonicalOptions } from "../../../core/IMetaheuristic";
import { SolutionBasic } from "../../../core/ISolution";
import type { MetaheuristicPluginImpl } from "../../../core/types";
import { clampPoint } from "../../../utils/bounds";

export interface GWOOptions extends CanonicalOptions {
  aStart?: number;
}

export class GreyWolfOptimizer extends CanonicalMetaheuristic<GWOOptions> {
  private _aStart: number = 2;

  protected setup(opts: GWOOptions): void {
    const pop = this._population ?? 30;
    if (pop < 3) {
      throw new Error(`gwo requires population >= 3 (got ${pop})`);
    }
    this._aStart = Number(opts.aStart ?? 2);
  }

  protected iterate(t: number): void {
    const N = this._group.length;
    const n = this._ndims;
    const T = Math.max(1, this._iterations!);
    const a = this._aStart * (1 - (t - 1) / T);

    // Sort wolves so 0 = alpha, 1 = beta, 2 = delta
    const order = Array.from({ length: N }, (_, i) => i).sort((i, j) =>
      this._toMax
        ? this._group[j].fitness - this._group[i].fitness
        : this._group[i].fitness - this._group[j].fitness
    );
    const xAlpha = [...this._group[order[0]].point];
    const xBeta = [...this._group[order[1]].point];
    const xDelta = [...this._group[order[2]].point];
    const leaders = new Set([order[0], order[1], order[2]]);

    for (let i = 0; i < N; i++) {
      if (leaders.has(i)) continue;
      if (this.budgetExhausted()) break;

      const xi = this._group[i].point;
      const next = new Array<number>(n);
      for (let j = 0; j < n; j++) {
        const A1 = 2 * a * this._rng.next() - a;
        const C1 = 2 * this._rng.next();
        const X1 = xAlpha[j] - A1 * Math.abs(C1 * xAlpha[j] - xi[j]);

        const A2 = 2 * a * this._rng.next() - a;
        const C2 = 2 * this._rng.next();
        const X2 = xBeta[j] - A2 * Math.abs(C2 * xBeta[j] - xi[j]);

        const A3 = 2 * a * this._rng.next() - a;
        const C3 = 2 * this._rng.next();
        const X3 = xDelta[j] - A3 * Math.abs(C3 * xDelta[j] - xi[j]);

        next[j] = (X1 + X2 + X3) / 3;
      }

      const clamped = clampPoint(next, this._min, this._max);
      const fit = this.evaluate(clamped);
      this._group[i] = new SolutionBasic(clamped, fit);
    }
  }
}

const gwoPlugin: MetaheuristicPluginImpl = {
  create(problem) {
    const instance = new GreyWolfOptimizer(problem);
    return {
      run: (params = {}) => instance.run(params as GWOOptions),
      runYielded: (params = {}) => instance.runYielded(params as GWOOptions),
    };
  },
};

export default gwoPlugin;
