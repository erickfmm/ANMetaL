import { CanonicalMetaheuristic, CanonicalOptions } from "../../../core/IMetaheuristic";
import { SolutionBasic } from "../../../core/ISolution";
import type { MetaheuristicPluginImpl } from "../../../core/types";
import { isInsideBounds } from "../../../utils/bounds";

const VALID_NEIGHBORHOODS = new Set(["gaussian", "uniform", "coordinate"]);

export interface SAOptions extends CanonicalOptions {
  coolingRate?: number;
  stepSize?: number;
  stepsPerTemperature?: number;
  initialTemperature?: number;
  initialAcceptance?: number;
  finalTemperature?: number;
  neighborhood?: string;
}

export class SimulatedAnnealing extends CanonicalMetaheuristic<SAOptions> {
  protected _coolingRate: number = 0.95;
  protected _stepSize: number = 0.1;
  protected _stepsPerTemp: number = 10;
  protected _initialTempOpt: number = 0;
  protected _initialAcceptance: number = 0.8;
  protected _finalTemp: number = 1e-6;
  protected _neighborhood: string = "gaussian";
  protected _T0: number = 1;
  protected _T: number = 1;
  protected _sigma: number = 1;

  protected setup(opts: SAOptions): void {
    if ((this._population ?? 0) < 1) {
      throw new Error(`sa requires population >= 1 (got ${this._population})`);
    }
    this._neighborhood = String(opts.neighborhood ?? "gaussian");
    if (!VALID_NEIGHBORHOODS.has(this._neighborhood)) {
      throw new Error(
        `Unknown SA neighborhood "${this._neighborhood}". Expected gaussian, uniform or coordinate.`
      );
    }
    this._coolingRate = Number(opts.coolingRate ?? 0.95);
    this._stepSize = Number(opts.stepSize ?? 0.1);
    this._stepsPerTemp = Math.max(1, Math.floor(Number(opts.stepsPerTemperature ?? 10)));
    this._initialTempOpt = Number(opts.initialTemperature ?? 0);
    this._initialAcceptance = Math.min(0.999, Math.max(0.01, Number(opts.initialAcceptance ?? 0.8)));
    this._finalTemp = Math.max(0, Number(opts.finalTemperature ?? 1e-6));
  }

  private _propose(x: number[], sigma: number): number[] {
    const n = x.length;
    const cand = [...x];
    if (this._neighborhood === "gaussian") {
      for (let j = 0; j < n; j++) cand[j] += this._rng.normal(0, sigma);
    } else if (this._neighborhood === "uniform") {
      for (let j = 0; j < n; j++) cand[j] += this._rng.nextFloat(-sigma, sigma);
    } else {
      const j = this._rng.nextInt(0, n);
      cand[j] += this._rng.nextFloat(-sigma, sigma);
    }
    return cand;
  }

  initializePopulation(populationSize: number): void {
    super.initializePopulation(populationSize);

    if (this._initialTempOpt > 0) {
      this._T0 = this._initialTempOpt;
    } else {
      const sigma0 = Math.max(1e-6, this._stepSize * this._width);
      let sumDelta = 0;
      let count = 0;
      for (let k = 0; k < 20; k++) {
        const a = this.randomPoint();
        const fa = this.evaluate(a);
        const b = this._propose(a, sigma0);
        if (isInsideBounds(b, this._min, this._max)) {
          const fb = this.evaluate(b);
          this.updateBest(a, fa);
          this.updateBest(b, fb);
          const diff = Math.abs(fb - fa);
          if (Number.isFinite(diff) && diff > 0) {
            sumDelta += diff;
            count++;
          }
        }
      }
      const meanDelta = count > 0 ? sumDelta / count : 1;
      this._T0 = Math.max(1e-6, -meanDelta / Math.log(this._initialAcceptance));
    }
    this._T = this._T0;
    this._sigma = Math.max(1e-6 * this._width, this._stepSize * this._width);
  }

  protected iterate(t: number, opts: SAOptions): void {
    const N = this._group.length;
    const sigma = this._sigma;

    if (opts.verbose && t === 1) {
      console.log(`SA T0=${this._T0}`);
    }

    let proposed = 0;
    let accepted = 0;

    for (let c = 0; c < N; c++) {
      let curPt = this._group[c].point;
      let curFit = this._group[c].fitness;

      for (let k = 0; k < this._stepsPerTemp; k++) {
        if (this.budgetExhausted()) break;
        proposed++;
        const cand = this._propose(curPt, sigma);
        if (!isInsideBounds(cand, this._min, this._max)) {
          continue; // REJECT out-of-box proposals without evaluation
        }
        const candFit = this.evaluate(cand);
        const delta = this._toMax ? curFit - candFit : candFit - curFit; // > 0 is worsening
        if (
          delta <= 0 ||
          (this._T > 0 && this._rng.next() < Math.exp(-delta / this._T))
        ) {
          curPt = cand;
          curFit = candFit;
          accepted++;
          this.updateBest(curPt, curFit);
        }
      }
      this._group[c] = new SolutionBasic(curPt, curFit);
    }

    // Corana-style acceptance-rate adaptive step size
    if (proposed > 0) {
      const rate = accepted / proposed;
      if (rate > 0.5) {
        this._sigma = Math.min(0.5 * this._width, this._sigma * 1.15);
      } else if (rate < 0.3) {
        this._sigma = Math.max(1e-7 * this._width, this._sigma * 0.82);
      }
    }

    this._T = Math.max(this._T * this._coolingRate, this._finalTemp);
  }
}

const saPlugin: MetaheuristicPluginImpl = {
  create(problem) {
    const instance = new SimulatedAnnealing(problem);
    return {
      run: (params = {}) => instance.run(params as SAOptions),
      runYielded: (params = {}) => instance.runYielded(params as SAOptions),
    };
  },
};

export default saPlugin;
