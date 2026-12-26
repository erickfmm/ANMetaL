import { CanonicalMetaheuristic, CanonicalOptions } from "../../../core/IMetaheuristic";
import { SolutionBasic } from "../../../core/ISolution";
import type { MetaheuristicPluginImpl } from "../../../core/types";
import { clampPoint } from "../../../utils/bounds";

export interface WOAOptions extends CanonicalOptions {
  aStart?: number;
  spiralB?: number;
}

export class WhaleOptimizer extends CanonicalMetaheuristic<WOAOptions> {
  private _aStart: number = 2;
  private _spiralB: number = 1;

  protected setup(opts: WOAOptions): void {
    const pop = this._population ?? 30;
    if (pop < 2) {
      throw new Error(`woa requires population >= 2 (got ${pop})`);
    }
    this._aStart = Number(opts.aStart ?? 2);
    this._spiralB = Number(opts.spiralB ?? 1);
  }

  protected iterate(t: number): void {
    const N = this._group.length;
    const n = this._ndims;
    const T = Math.max(1, this._iterations!);
    const a = this._aStart * (1 - (t - 1) / T);
    const bestIdx = this._findBestIndex();
    const xStar = [...this._best!.point];
    const snapshot = this._group.map((s) => [...s.point]);

    for (let i = 0; i < N; i++) {
      if (i === bestIdx) continue;
      if (this.budgetExhausted()) break;

      const xi = snapshot[i];
      const r = this._rng.next();
      const A = 2 * a * r - a;
      const C = 2 * this._rng.next();
      const p = this._rng.next();
      const l = this._rng.nextFloat(-1, 1);
      const next = new Array<number>(n);

      if (p < 0.5) {
        if (Math.abs(A) < 1) {
          for (let j = 0; j < n; j++) {
            const D = Math.abs(C * xStar[j] - xi[j]);
            next[j] = xStar[j] - A * D;
          }
        } else {
          const randIdx = this._rng.nextInt(0, N);
          const xRand = snapshot[randIdx];
          for (let j = 0; j < n; j++) {
            const D = Math.abs(C * xRand[j] - xi[j]);
            next[j] = xRand[j] - A * D;
          }
        }
      } else {
        const spiralFactor = Math.exp(this._spiralB * l) * Math.cos(2 * Math.PI * l);
        for (let j = 0; j < n; j++) {
          const Dp = Math.abs(xStar[j] - xi[j]);
          next[j] = Dp * spiralFactor + xStar[j];
        }
      }

      const clamped = clampPoint(next, this._min, this._max);
      const fit = this.evaluate(clamped);
      this._group[i] = new SolutionBasic(clamped, fit);
    }
  }
}

const woaPlugin: MetaheuristicPluginImpl = {
  create(problem) {
    const instance = new WhaleOptimizer(problem);
    return {
      run: (params = {}) => instance.run(params as WOAOptions),
      runYielded: (params = {}) => instance.runYielded(params as WOAOptions),
    };
  },
};

export default woaPlugin;
