import { LeapOptions, StagnationDetector } from "../../../core/leap";
import type { MetaheuristicPluginImpl } from "../../../core/types";
import { CMAES, CMAESOptions } from "../cmaes/index";

export interface CMAESWithLeapOptions extends CMAESOptions, Partial<LeapOptions> {}

export class CMAESWithLeap extends CMAES {
  private _detector!: StagnationDetector;
  private _leapPercentage: number = 0.5;

  protected setup(opts: CMAESWithLeapOptions): void {
    super.setup(opts);
    this._leapPercentage = Number(opts.leapPercentage ?? 0.5);
    this._detector = new StagnationDetector({
      stagnationVariation: Number(opts.stagnationVariation ?? 0.2),
      itsStagnation: opts.itsStagnation === null ? null : Number(opts.itsStagnation ?? 5),
      leapPercentage: this._leapPercentage,
    });
  }

  protected afterIteration(iteration: number): void {
    if (this._best && this._detector.check(iteration, this._best.fitness)) {
      this.reinitializeRandom(this._leapPercentage);
      this.resetDistribution();
    }
  }
}

const cmaesWithLeapPlugin: MetaheuristicPluginImpl = {
  create(problem) {
    const instance = new CMAESWithLeap(problem);
    return {
      run: (params = {}) => instance.run(params as CMAESWithLeapOptions),
      runYielded: (params = {}) => instance.runYielded(params as CMAESWithLeapOptions),
    };
  },
};

export default cmaesWithLeapPlugin;
