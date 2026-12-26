import { LeapOptions, StagnationDetector } from "../../../core/leap";
import type { MetaheuristicPluginImpl } from "../../../core/types";
import { GreyWolfOptimizer, GWOOptions } from "../gwo/index";

export interface GWOWithLeapOptions extends GWOOptions, Partial<LeapOptions> {}

export class GWOWithLeap extends GreyWolfOptimizer {
  private _detector!: StagnationDetector;
  private _leapPercentage: number = 0.5;

  protected setup(opts: GWOWithLeapOptions): void {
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
    }
  }
}

const gwoWithLeapPlugin: MetaheuristicPluginImpl = {
  create(problem) {
    const instance = new GWOWithLeap(problem);
    return {
      run: (params = {}) => instance.run(params as GWOWithLeapOptions),
      runYielded: (params = {}) => instance.runYielded(params as GWOWithLeapOptions),
    };
  },
};

export default gwoWithLeapPlugin;
