import { CanonicalMetaheuristic, CanonicalOptions } from "../../../core/IMetaheuristic";
import { SolutionBasic } from "../../../core/ISolution";
import type { MetaheuristicPluginImpl } from "../../../core/types";
import { isInsideBounds } from "../../../utils/bounds";

export interface TabuOptions extends CanonicalOptions {
  tabuTenure?: number;
  neighbors?: number;
  stepSize?: number;
  aspiration?: boolean;
}

interface TabuChainState {
  tabuQueue: string[];
  tabuSet: Set<string>;
  step: number;
  stagnation: number;
}

export class ContinuousTabuSearch extends CanonicalMetaheuristic<TabuOptions> {
  private _tenure: number = 7;
  private _neighbors: number = 10;
  private _stepSize: number = 0.05;
  private _aspiration: boolean = true;
  private _chains: TabuChainState[] = [];

  protected setup(opts: TabuOptions): void {
    if ((this._population ?? 0) < 1) {
      throw new Error(`tabu requires population >= 1 (got ${this._population})`);
    }
    this._tenure = Math.max(1, Math.floor(Number(opts.tabuTenure ?? 7)));
    this._neighbors = Math.max(2, Math.floor(Number(opts.neighbors ?? 10)));
    this._stepSize = Number(opts.stepSize ?? 0.05);
    this._aspiration = Boolean(opts.aspiration ?? true);
  }

  private _cellKey(pt: number[], step: number): string {
    const scale = Math.max(step * 0.5, 1e-9);
    return pt.map((v) => Math.round(v / scale)).join(",");
  }

  private _pushTabu(chain: TabuChainState, key: string): void {
    if (chain.tabuSet.has(key)) return;
    chain.tabuQueue.push(key);
    chain.tabuSet.add(key);
    while (chain.tabuQueue.length > this._tenure) {
      const oldest = chain.tabuQueue.shift()!;
      chain.tabuSet.delete(oldest);
    }
  }

  initializePopulation(populationSize: number): void {
    super.initializePopulation(populationSize);
    const s0 = Math.max(1e-6, this._stepSize * this._width);
    this._chains = this._group.map((sol) => {
      const chain: TabuChainState = {
        tabuQueue: [],
        tabuSet: new Set(),
        step: s0,
        stagnation: 0,
      };
      this._pushTabu(chain, this._cellKey(sol.point, s0));
      return chain;
    });
  }

  protected iterate(): void {
    const N = this._group.length;
    const n = this._ndims;
    const s0 = Math.max(1e-6, this._stepSize * this._width);
    const minStep = 1e-6 * Math.max(1, this._width);

    for (let i = 0; i < N; i++) {
      if (this.budgetExhausted()) break;
      const cur = this._group[i];
      const chain = this._chains[i];

      let chosenPt: number[] | null = null;
      let chosenFit = this._toMax ? -Infinity : Infinity;
      let fallbackPt: number[] | null = null;
      let fallbackFit = this._toMax ? -Infinity : Infinity;

      for (let k = 0; k < this._neighbors; k++) {
        if (this.budgetExhausted()) break;
        const cand = new Array<number>(n);
        for (let j = 0; j < n; j++) {
          cand[j] = cur.point[j] + chain.step * this._rng.normal(0, 1);
        }
        if (!isInsideBounds(cand, this._min, this._max)) continue;
        const fit = this.evaluate(cand);
        const key = this._cellKey(cand, chain.step);
        const isTabu = chain.tabuSet.has(key);
        const aspirated = this._aspiration && this.isBetter(fit, this._best!.fitness);

        if (!isTabu || aspirated) {
          if (chosenPt === null || this.isBetter(fit, chosenFit)) {
            chosenPt = cand;
            chosenFit = fit;
          }
        }
        if (fallbackPt === null || this.isBetter(fit, fallbackFit)) {
          fallbackPt = cand;
          fallbackFit = fit;
        }
      }

      const nextPt = chosenPt ?? fallbackPt;
      const nextFit = chosenPt !== null ? chosenFit : fallbackFit;

      if (nextPt !== null) {
        const improved = this.isBetter(nextFit, cur.fitness);
        this._group[i] = new SolutionBasic(nextPt, nextFit);
        this._pushTabu(chain, this._cellKey(nextPt, chain.step));
        this.updateBest(nextPt, nextFit);

        if (improved) {
          chain.stagnation = 0;
        } else {
          chain.stagnation++;
          if (chain.stagnation >= this._tenure) {
            chain.step *= 0.5;
            chain.stagnation = 0;
            if (chain.step < minStep && !this.budgetExhausted()) {
              const restart = this.randomPoint();
              const rFit = this.evaluate(restart);
              this._group[i] = new SolutionBasic(restart, rFit);
              chain.step = s0;
              chain.tabuQueue = [];
              chain.tabuSet.clear();
              this._pushTabu(chain, this._cellKey(restart, s0));
              this.updateBest(restart, rFit);
            }
          }
        }
      }
    }
  }
}

const tabuPlugin: MetaheuristicPluginImpl = {
  create(problem) {
    const instance = new ContinuousTabuSearch(problem);
    return {
      run: (params = {}) => instance.run(params as TabuOptions),
      runYielded: (params = {}) => instance.runYielded(params as TabuOptions),
    };
  },
};

export default tabuPlugin;
