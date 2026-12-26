import { CanonicalMetaheuristic, CanonicalOptions } from "../../../core/IMetaheuristic";
import { SolutionBasic } from "../../../core/ISolution";
import type { MetaheuristicPluginImpl } from "../../../core/types";
import { clampPoint } from "../../../utils/bounds";

export class BigBangBigCrunch extends CanonicalMetaheuristic<CanonicalOptions> {
  protected setup(): void {
    if ((this._population ?? 0) < 2) {
      throw new Error(`bbbc requires population >= 2 (got ${this._population})`);
    }
  }

  protected iterate(t: number): void {
    const N = this._group.length;
    const n = this._ndims;
    const eps = 1e-12;

    let fRef = this._group[0].fitness;
    for (let i = 1; i < N; i++) {
      if (this._toMax ? this._group[i].fitness > fRef : this._group[i].fitness < fRef) {
        fRef = this._group[i].fitness;
      }
    }

    const xc = new Array<number>(n).fill(0);
    let sumW = 0;
    for (let i = 0; i < N; i++) {
      const gap = this._toMax ? fRef - this._group[i].fitness : this._group[i].fitness - fRef;
      const w = 1 / (Math.max(0, gap) + eps);
      sumW += w;
      for (let j = 0; j < n; j++) xc[j] += w * this._group[i].point[j];
    }
    for (let j = 0; j < n; j++) xc[j] /= sumW;

    const elite = new SolutionBasic([...this._best!.point], this._best!.fitness);
    const scale = this._width / (2 * t);
    const nextGroup: SolutionBasic[] = [elite];

    for (let i = 1; i < N; i++) {
      if (this.budgetExhausted()) break;
      const cand = new Array<number>(n);
      for (let j = 0; j < n; j++) {
        cand[j] = xc[j] + this._rng.normal(0, 1) * scale;
      }
      const clamped = clampPoint(cand, this._min, this._max);
      const fit = this.evaluate(clamped);
      nextGroup.push(new SolutionBasic(clamped, fit));
    }

    while (nextGroup.length < N) {
      nextGroup.push(new SolutionBasic([...this._group[nextGroup.length].point], this._group[nextGroup.length].fitness));
    }
    this._group = nextGroup;
  }
}

const bbbcPlugin: MetaheuristicPluginImpl = {
  create(problem) {
    const instance = new BigBangBigCrunch(problem);
    return {
      run: (params = {}) => instance.run(params as CanonicalOptions),
      runYielded: (params = {}) => instance.runYielded(params as CanonicalOptions),
    };
  },
};

export default bbbcPlugin;
