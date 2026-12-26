import { CanonicalMetaheuristic, CanonicalOptions } from "../../../core/IMetaheuristic";
import { SolutionBasic } from "../../../core/ISolution";
import type { MetaheuristicPluginImpl } from "../../../core/types";
import { clampPoint } from "../../../utils/bounds";

export interface NelderMeadOptions extends CanonicalOptions {
  alpha?: number;
  gamma?: number;
  rho?: number;
  sigma?: number;
  initialStep?: number;
}

interface SimplexVertex {
  raw: number[];
  clamped: number[];
  trueFit: number;
  rankFit: number;
}

export class NelderMeadSimplex extends CanonicalMetaheuristic<NelderMeadOptions> {
  private _alpha: number = 1;
  private _gamma: number = 2;
  private _rho: number = 0.5;
  private _sigma: number = 0.5;
  private _initialStep: number = 0.05;
  private _vertices: SimplexVertex[] = [];

  protected setup(opts: NelderMeadOptions): void {
    this._alpha = Number(opts.alpha ?? 1);
    this._gamma = Number(opts.gamma ?? 2);
    this._rho = Number(opts.rho ?? 0.5);
    this._sigma = Number(opts.sigma ?? 0.5);
    this._initialStep = Number(opts.initialStep ?? 0.05);
    // Nelder-Mead simplex always has n + 1 vertices
    this._population = this._ndims + 1;
  }

  private _evalVertex(raw: number[]): SimplexVertex {
    const clamped = clampPoint(raw, this._min, this._max);
    const trueFit = this.evaluate(clamped);
    let sqDist = 0;
    for (let j = 0; j < raw.length; j++) {
      const diff = raw[j] - clamped[j];
      sqDist += diff * diff;
    }
    const pen = 1e3 * sqDist;
    const rankFit = Number.isFinite(trueFit)
      ? this._toMax
        ? trueFit - pen
        : trueFit + pen
      : trueFit;
    this.updateBest(clamped, trueFit);
    return { raw, clamped, trueFit, rankFit };
  }

  private _syncGroup(): void {
    this._group = this._vertices.map((v) => new SolutionBasic([...v.clamped], v.trueFit));
  }

  initializePopulation(): void {
    const n = this._ndims;
    const x0 = this.randomPoint();
    const step = Math.max(1e-6, this._initialStep * this._width);
    this._vertices = [this._evalVertex(x0)];
    for (let j = 0; j < n; j++) {
      const v = [...x0];
      v[j] = v[j] + step <= this._max ? v[j] + step : Math.max(this._min, v[j] - step);
      this._vertices.push(this._evalVertex(v));
    }
    this._syncGroup();
  }

  protected iterate(): void {
    const n = this._ndims;
    if (this._vertices.length < n + 1) return;

    this._vertices.sort((a, b) =>
      this._toMax ? b.rankFit - a.rankFit : a.rankFit - b.rankFit
    );

    const best = this._vertices[0];
    const secondWorst = this._vertices[n - 1];
    const worst = this._vertices[n];

    const centroid = new Array<number>(n).fill(0);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) centroid[j] += this._vertices[i].raw[j];
    }
    for (let j = 0; j < n; j++) centroid[j] /= n;

    // Reflection
    const xr = centroid.map((c, j) => c + this._alpha * (c - worst.raw[j]));
    const vr = this._evalVertex(xr);

    if (this.isBetter(vr.rankFit, best.rankFit)) {
      // Expansion
      if (!this.budgetExhausted()) {
        const xe = centroid.map((c, j) => c + this._gamma * (xr[j] - c));
        const ve = this._evalVertex(xe);
        this._vertices[n] = this.isBetter(ve.rankFit, vr.rankFit) ? ve : vr;
      } else {
        this._vertices[n] = vr;
      }
    } else if (this.isBetter(vr.rankFit, secondWorst.rankFit)) {
      this._vertices[n] = vr;
    } else {
      // Contraction (outside or inside)
      const outside = this.isBetter(vr.rankFit, worst.rankFit);
      const xc = outside
        ? centroid.map((c, j) => c + this._rho * (xr[j] - c))
        : centroid.map((c, j) => c - this._rho * (c - worst.raw[j]));
      let contracted = false;
      if (!this.budgetExhausted()) {
        const vc = this._evalVertex(xc);
        const refFit = outside ? vr.rankFit : worst.rankFit;
        if (this.isBetter(vc.rankFit, refFit)) {
          this._vertices[n] = vc;
          contracted = true;
        }
      }
      if (!contracted) {
        // Shrink towards best
        for (let i = 1; i <= n; i++) {
          if (this.budgetExhausted()) break;
          const xs = best.raw.map((b, j) => b + this._sigma * (this._vertices[i].raw[j] - b));
          this._vertices[i] = this._evalVertex(xs);
        }
      }
    }

    this._syncGroup();
  }
}

const nelderMeadPlugin: MetaheuristicPluginImpl = {
  create(problem) {
    const instance = new NelderMeadSimplex(problem);
    return {
      run: (params = {}) => instance.run(params as NelderMeadOptions),
      runYielded: (params = {}) => instance.runYielded(params as NelderMeadOptions),
    };
  },
};

export default nelderMeadPlugin;
