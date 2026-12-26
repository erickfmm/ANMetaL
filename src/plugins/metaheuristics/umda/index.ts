import { CanonicalMetaheuristic, CanonicalOptions } from "../../../core/IMetaheuristic";
import { SolutionBasic } from "../../../core/ISolution";
import type { MetaheuristicPluginImpl } from "../../../core/types";
import { clampPoint } from "../../../utils/bounds";
import { truncate } from "../../../utils/selection";

export interface UmdaOptions extends CanonicalOptions {
  selectionRatio?: number;
  eliteCount?: number;
  varianceFloor?: number;
}

export class UmdaGaussian extends CanonicalMetaheuristic<UmdaOptions> {
  private _selectionRatio: number = 0.5;
  private _eliteCount: number = 1;
  private _varianceFloor: number = 0;

  protected setup(opts: UmdaOptions): void {
    const pop = this._population ?? 30;
    if (pop < 4) {
      throw new Error(`umda requires population >= 4 (got ${pop})`);
    }
    this._selectionRatio = Number(opts.selectionRatio ?? 0.5);
    this._eliteCount = Math.max(0, Math.min(pop - 1, Math.floor(Number(opts.eliteCount ?? 1))));
    this._varianceFloor = Math.max(0, Number(opts.varianceFloor ?? 0));
  }

  protected iterate(): void {
    const N = this._group.length;
    const n = this._ndims;
    const K = Math.max(2, Math.min(N, Math.ceil(this._selectionRatio * N)));
    const selected = truncate(this._group, K, this._toMax);

    const mean = new Array<number>(n).fill(0);
    for (const s of selected) {
      for (let j = 0; j < n; j++) mean[j] += s.point[j];
    }
    for (let j = 0; j < n; j++) mean[j] /= K;

    const std = new Array<number>(n).fill(0);
    for (const s of selected) {
      for (let j = 0; j < n; j++) {
        const diff = s.point[j] - mean[j];
        std[j] += diff * diff;
      }
    }
    const minStd = this._varianceFloor * this._width;
    for (let j = 0; j < n; j++) {
      std[j] = Math.max(Math.sqrt(std[j] / K), minStd);
    }

    const elites = selected
      .slice(0, this._eliteCount)
      .map((s) => new SolutionBasic([...s.point], s.fitness));

    const next: SolutionBasic[] = [...elites];
    while (next.length < N && !this.budgetExhausted()) {
      const pt = new Array<number>(n);
      for (let j = 0; j < n; j++) {
        pt[j] = mean[j] + std[j] * this._rng.normal(0, 1);
      }
      const clamped = clampPoint(pt, this._min, this._max);
      const fit = this.evaluate(clamped);
      next.push(new SolutionBasic(clamped, fit));
    }

    while (next.length < N) {
      next.push(new SolutionBasic([...this._group[next.length].point], this._group[next.length].fitness));
    }
    this._group = next;
  }
}

const umdaPlugin: MetaheuristicPluginImpl = {
  create(problem) {
    const instance = new UmdaGaussian(problem);
    return {
      run: (params = {}) => instance.run(params as UmdaOptions),
      runYielded: (params = {}) => instance.runYielded(params as UmdaOptions),
    };
  },
};

export default umdaPlugin;
