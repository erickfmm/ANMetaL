import { CanonicalMetaheuristic, CanonicalOptions } from "../../../core/IMetaheuristic";
import { SolutionBasic } from "../../../core/ISolution";
import type { MetaheuristicPluginImpl, NormalizedMetaheuristicProblem } from "../../../core/types";
import {
  inversionMutation,
  isPermutationProblem,
  swapMutation,
} from "../../../utils/permutation";

const VALID_NEIGHBORHOODS = new Set(["auto", "category", "swap", "invert"]);

export interface SACategoricalOptions extends CanonicalOptions {
  coolingRate?: number;
  stepsPerTemperature?: number;
  initialTemperature?: number;
  initialAcceptance?: number;
  finalTemperature?: number;
  neighborhood?: string;
}

export class SimulatedAnnealingCategorical extends CanonicalMetaheuristic<SACategoricalOptions> {
  private _categorics: (number | string)[][];
  private _isPerm: boolean;
  private _coolingRate: number = 0.95;
  private _stepsPerTemp: number = 10;
  private _initialTempOpt: number = 0;
  private _initialAcceptance: number = 0.8;
  private _finalTemp: number = 1e-6;
  private _neighborhood: string = "auto";
  private _T0: number = 1;
  private _T: number = 1;

  constructor(problem: NormalizedMetaheuristicProblem) {
    super(problem);
    if (!problem.categorics || problem.categorics.length !== problem.ndims) {
      throw new Error("sa-categorical requires a categorical problem with categorics defined");
    }
    this._categorics = problem.categorics;
    this._isPerm = isPermutationProblem(problem);
  }

  protected setup(opts: SACategoricalOptions): void {
    if ((this._population ?? 0) < 1) {
      throw new Error(`sa-categorical requires population >= 1 (got ${this._population})`);
    }
    this._neighborhood = String(opts.neighborhood ?? "auto");
    if (!VALID_NEIGHBORHOODS.has(this._neighborhood)) {
      throw new Error(
        `Unknown sa-categorical neighborhood "${this._neighborhood}". Expected auto, category, swap or invert.`
      );
    }
    this._coolingRate = Number(opts.coolingRate ?? 0.95);
    this._stepsPerTemp = Math.max(1, Math.floor(Number(opts.stepsPerTemperature ?? 10)));
    this._initialTempOpt = Number(opts.initialTemperature ?? 0);
    this._initialAcceptance = Math.min(0.999, Math.max(0.01, Number(opts.initialAcceptance ?? 0.8)));
    this._finalTemp = Math.max(0, Number(opts.finalTemperature ?? 1e-6));
  }

  protected randomPoint(): any[] {
    if (this._isPerm) {
      return this._rng.shuffle([...this._categorics[0]]);
    }
    return this._categorics.map((cats) => this._rng.choice(cats));
  }

  private _neighbour(x: any[]): any[] {
    const mode =
      this._neighborhood === "auto"
        ? this._isPerm
          ? this._rng.next() < 0.7
            ? "invert"
            : "swap"
          : "category"
        : this._neighborhood;

    if (mode === "invert") return inversionMutation(this._rng, x);
    if (mode === "swap") return swapMutation(this._rng, x);

    const out = [...x];
    const j = this._rng.nextInt(0, this._ndims);
    const cats = this._categorics[j];
    if (cats.length > 1) {
      let nextVal = this._rng.choice(cats);
      let guard = 0;
      while (nextVal === out[j] && guard < 10) {
        nextVal = this._rng.choice(cats);
        guard++;
      }
      out[j] = nextVal;
    }
    return out;
  }

  initializePopulation(populationSize: number): void {
    this._group = [];
    for (let i = 0; i < populationSize; i++) {
      const pt = this.repairFunction(this.randomPoint());
      const fit = this.evaluate(pt);
      this._group.push(new SolutionBasic(pt, fit));
    }
    const best = this.findBestSolution(this._group);
    this._best = new SolutionBasic([...best.point], best.fitness);

    if (this._initialTempOpt > 0) {
      this._T0 = this._initialTempOpt;
    } else {
      let sumDelta = 0;
      let count = 0;
      for (let k = 0; k < 20; k++) {
        const a = this.repairFunction(this.randomPoint());
        const fa = this.evaluate(a);
        const b = this.repairFunction(this._neighbour(a));
        const fb = this.evaluate(b);
        this.updateBest(a, fa);
        this.updateBest(b, fb);
        const diff = Math.abs(fb - fa);
        if (Number.isFinite(diff) && diff > 0) {
          sumDelta += diff;
          count++;
        }
      }
      const meanDelta = count > 0 ? sumDelta / count : 1;
      this._T0 = Math.max(1e-6, -meanDelta / Math.log(this._initialAcceptance));
    }
    this._T = this._T0;
  }

  protected iterate(): void {
    const N = this._group.length;
    for (let c = 0; c < N; c++) {
      let curPt = this._group[c].point;
      let curFit = this._group[c].fitness;

      for (let k = 0; k < this._stepsPerTemp; k++) {
        if (this.budgetExhausted()) break;
        const cand = this.repairFunction(this._neighbour(curPt));
        const candFit = this.evaluate(cand);
        const delta = this._toMax ? curFit - candFit : candFit - curFit;
        if (
          delta <= 0 ||
          (this._T > 0 && this._rng.next() < Math.exp(-delta / this._T))
        ) {
          curPt = cand;
          curFit = candFit;
          this.updateBest(curPt, curFit);
        }
      }
      this._group[c] = new SolutionBasic(curPt, curFit);
    }

    this._T = Math.max(this._T * this._coolingRate, this._finalTemp);
  }
}

const saCategoricalPlugin: MetaheuristicPluginImpl = {
  create(problem) {
    const instance = new SimulatedAnnealingCategorical(problem);
    return {
      run: (params = {}) => instance.run(params as SACategoricalOptions),
      runYielded: (params = {}) => instance.runYielded(params as SACategoricalOptions),
    };
  },
};

export default saCategoricalPlugin;
