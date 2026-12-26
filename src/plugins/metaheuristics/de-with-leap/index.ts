import { LeapOptions, StagnationDetector } from "../../../core/leap";
import type { MetaheuristicPluginImpl } from "../../../core/types";
import { DEOptions, DifferentialEvolution } from "../de/index";

export interface DEWithLeapOptions extends DEOptions, Partial<LeapOptions> {}

export class DEWithLeap extends DifferentialEvolution {
  private _detector!: StagnationDetector;
  private _leapPercentage: number = 0.5;

  protected setup(opts: DEWithLeapOptions): void {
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

const deWithLeapPlugin: MetaheuristicPluginImpl = {
  create(problem) {
    const instance = new DEWithLeap(problem);
    return {
      run: (params = {}) => instance.run(params as DEWithLeapOptions),
      runYielded: (params = {}) => instance.runYielded(params as DEWithLeapOptions),
    };
  },
};

export default deWithLeapPlugin;
