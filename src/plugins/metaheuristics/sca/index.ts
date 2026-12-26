import { CanonicalMetaheuristic, CanonicalOptions } from "../../../core/IMetaheuristic";
import { SolutionBasic } from "../../../core/ISolution";
import type { MetaheuristicPluginImpl } from "../../../core/types";
import { clampPoint } from "../../../utils/bounds";

export interface SCAOptions extends CanonicalOptions {
  a?: number;
}

export class SineCosineAlgorithm extends CanonicalMetaheuristic<SCAOptions> {
  private _a: number = 2;

  protected setup(opts: SCAOptions): void {
    if ((this._population ?? 0) < 1) {
      throw new Error(`sca requires population >= 1 (got ${this._population})`);
    }
    this._a = Number(opts.a ?? 2);
  }

  protected iterate(t: number): void {
    const N = this._group.length;
    const n = this._ndims;
    const T = Math.max(1, this._iterations!);
    const r1 = this._a * (1 - t / T);
    const dest = [...this._best!.point];

    for (let i = 0; i < N; i++) {
      if (this.budgetExhausted()) break;
      const xi = this._group[i].point;
      const next = new Array<number>(n);
      for (let j = 0; j < n; j++) {
        const r2 = this._rng.nextFloat(0, 2 * Math.PI);
        const r3 = this._rng.nextFloat(0, 2);
        const r4 = this._rng.next();
        const diff = Math.abs(r3 * dest[j] - xi[j]);
        next[j] = r4 < 0.5 ? xi[j] + r1 * Math.sin(r2) * diff : xi[j] + r1 * Math.cos(r2) * diff;
      }
      const clamped = clampPoint(next, this._min, this._max);
      const fit = this.evaluate(clamped);
      this._group[i] = new SolutionBasic(clamped, fit);
    }
  }
}

const scaPlugin: MetaheuristicPluginImpl = {
  create(problem) {
    const instance = new SineCosineAlgorithm(problem);
    return {
      run: (params = {}) => instance.run(params as SCAOptions),
      runYielded: (params = {}) => instance.runYielded(params as SCAOptions),
    };
  },
};

export default scaPlugin;
