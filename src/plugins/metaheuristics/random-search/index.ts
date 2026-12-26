import { CanonicalMetaheuristic, CanonicalOptions } from "../../../core/IMetaheuristic";
import { SolutionBasic } from "../../../core/ISolution";
import type { MetaheuristicPluginImpl } from "../../../core/types";

export class RandomSearch extends CanonicalMetaheuristic<CanonicalOptions> {
  protected setup(): void {
    if ((this._population ?? 0) < 1) {
      throw new Error(`random-search requires population >= 1 (got ${this._population})`);
    }
  }

  protected iterate(): void {
    const pop = this._population!;
    const next: SolutionBasic[] = [];
    for (let i = 0; i < pop; i++) {
      if (this.budgetExhausted()) break;
      const pt = this.randomPoint();
      const fit = this.evaluate(pt);
      next.push(new SolutionBasic(pt, fit));
    }
    if (next.length > 0) {
      this._group = next;
    }
  }
}

const randomSearchPlugin: MetaheuristicPluginImpl = {
  create(problem) {
    const instance = new RandomSearch(problem);
    return {
      run: (params = {}) => instance.run(params as CanonicalOptions),
      runYielded: (params = {}) => instance.runYielded(params as CanonicalOptions),
    };
  },
};

export default randomSearchPlugin;
