import { CanonicalMetaheuristic, CanonicalOptions } from "../../../core/IMetaheuristic";
import { SolutionBasic } from "../../../core/ISolution";
import type { MetaheuristicPluginImpl } from "../../../core/types";
import { clampPoint } from "../../../utils/bounds";

export class TeachingLearningBO extends CanonicalMetaheuristic<CanonicalOptions> {
  protected setup(): void {
    if ((this._population ?? 0) < 2) {
      throw new Error(`tlbo requires population >= 2 (got ${this._population})`);
    }
  }

  protected iterate(): void {
    const N = this._group.length;
    const n = this._ndims;

    // Teacher phase
    const teacher = this.findBestSolution(this._group);
    const teacherPt = [...teacher.point];
    const mean = new Array<number>(n).fill(0);
    for (const s of this._group) {
      for (let j = 0; j < n; j++) mean[j] += s.point[j];
    }
    for (let j = 0; j < n; j++) mean[j] /= N;

    for (let i = 0; i < N; i++) {
      if (this.budgetExhausted()) break;
      const tf = this._rng.next() < 0.5 ? 1 : 2;
      const xi = this._group[i].point;
      const cand = new Array<number>(n);
      for (let j = 0; j < n; j++) {
        cand[j] = xi[j] + this._rng.next() * (teacherPt[j] - tf * mean[j]);
      }
      const clamped = clampPoint(cand, this._min, this._max);
      const fit = this.evaluate(clamped);
      if (this.isBetter(fit, this._group[i].fitness)) {
        this._group[i] = new SolutionBasic(clamped, fit);
      }
    }

    // Learner phase
    for (let i = 0; i < N; i++) {
      if (this.budgetExhausted()) break;
      let partner = this._rng.nextInt(0, N);
      while (partner === i) partner = this._rng.nextInt(0, N);
      const xi = this._group[i].point;
      const xj = this._group[partner].point;
      const iBetter = this.isBetter(this._group[i].fitness, this._group[partner].fitness);
      const cand = new Array<number>(n);
      for (let j = 0; j < n; j++) {
        const diff = iBetter ? xi[j] - xj[j] : xj[j] - xi[j];
        cand[j] = xi[j] + this._rng.next() * diff;
      }
      const clamped = clampPoint(cand, this._min, this._max);
      const fit = this.evaluate(clamped);
      if (this.isBetter(fit, this._group[i].fitness)) {
        this._group[i] = new SolutionBasic(clamped, fit);
      }
    }
  }
}

const tlboPlugin: MetaheuristicPluginImpl = {
  create(problem) {
    const instance = new TeachingLearningBO(problem);
    return {
      run: (params = {}) => instance.run(params as CanonicalOptions),
      runYielded: (params = {}) => instance.runYielded(params as CanonicalOptions),
    };
  },
};

export default tlboPlugin;
