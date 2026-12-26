import { LeapOptions, StagnationDetector } from "../../../core/leap";
import type { MetaheuristicPluginImpl } from "../../../core/types";
import { SAOptions, SimulatedAnnealing } from "../sa/index";

export interface SAWithLeapOptions extends SAOptions, Partial<LeapOptions> {}

export class SAWithLeap extends SimulatedAnnealing {
  private _detector!: StagnationDetector;
  private _leapPercentage: number = 0.5;

  protected setup(opts: SAWithLeapOptions): void {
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
      // Reheat temperature, reset adaptive step size, and leap a fraction of chains
      this._T = this._T0;
      this._sigma = Math.max(1e-6 * this._width, this._stepSize * this._width);
      this.reinitializeRandom(this._leapPercentage);
    }
  }
}

const saWithLeapPlugin: MetaheuristicPluginImpl = {
  create(problem) {
    const instance = new SAWithLeap(problem);
    return {
      run: (params = {}) => instance.run(params as SAWithLeapOptions),
      runYielded: (params = {}) => instance.runYielded(params as SAWithLeapOptions),
    };
  },
};

export default saWithLeapPlugin;
