import type { GoldStandardInstance, GoldStandardPluginImpl, PluginLimits } from "./types";
import { SeededRandom } from "../utils/random";
import { matVec, randomRotationMatrix } from "../utils/linalg";

export interface NonlinearBenchmarkSpec {
  id: string;
  fixedDims?: number;
  dimMultiple?: number;
  limits: PluginLimits | ((ndims: number) => PluginLimits);
  theoreticalOptimum: number | null;
  optimizationType?: "min" | "max";
  func: (x: number[]) => number;
}

function resolveShiftVector(
  shiftParam: unknown,
  ndims: number,
  lower: number[],
  upper: number[]
): number[] | null {
  if (shiftParam === undefined || shiftParam === null) return null;
  if (Array.isArray(shiftParam)) {
    const vec = new Array<number>(ndims);
    let nonZero = false;
    for (let i = 0; i < ndims; i++) {
      const s = Number(shiftParam[i] ?? 0) * (upper[i] - lower[i]);
      if (s !== 0) nonZero = true;
      vec[i] = s;
    }
    return nonZero ? vec : null;
  }
  const scalar = Number(shiftParam);
  if (!Number.isFinite(scalar) || scalar === 0) return null;
  return Array.from({ length: ndims }, (_, i) => scalar * (upper[i] - lower[i]));
}

export function createNonlinearBenchmarkImpl(spec: NonlinearBenchmarkSpec): GoldStandardPluginImpl {
  const optimizationType = spec.optimizationType ?? "min";
  const toMax = optimizationType === "max";

  const buildTransform = (
    ndims: number,
    limits: PluginLimits,
    params: Record<string, unknown>
  ): ((point: number[]) => number[]) => {
    const lower = Array.isArray(limits.min)
      ? limits.min
      : new Array<number>(ndims).fill(limits.min);
    const upper = Array.isArray(limits.max)
      ? limits.max
      : new Array<number>(ndims).fill(limits.max);

    const shiftVec = resolveShiftVector(params.shift, ndims, lower, upper);
    const rotSeed =
      params.rotationSeed !== undefined && params.rotationSeed !== null
        ? Number(params.rotationSeed)
        : null;
    const rotMatrix =
      rotSeed !== null && Number.isFinite(rotSeed)
        ? randomRotationMatrix(new SeededRandom(rotSeed), ndims)
        : null;

    if (!shiftVec && !rotMatrix) {
      return (point: number[]) => point;
    }
    return (point: number[]) => {
      const shifted = shiftVec
        ? point.map((v, i) => v - shiftVec[i])
        : point;
      return rotMatrix ? matVec(rotMatrix, shifted) : shifted;
    };
  };

  const resolveLimits = (ndims: number): PluginLimits => {
    const raw = typeof spec.limits === "function" ? spec.limits(ndims) : spec.limits;
    return {
      min: Array.isArray(raw.min) ? [...raw.min] : raw.min,
      max: Array.isArray(raw.max) ? [...raw.max] : raw.max,
    };
  };

  return {
    create(params: Record<string, unknown> = {}): GoldStandardInstance {
      let ndims = spec.fixedDims ?? Number(params.dimensions ?? 2);
      if (spec.dimMultiple && spec.dimMultiple > 1) {
        ndims = Math.max(spec.dimMultiple, Math.ceil(ndims / spec.dimMultiple) * spec.dimMultiple);
      }
      const limits = resolveLimits(ndims);
      const minValue = Array.isArray(limits.min) ? Math.min(...limits.min) : limits.min;
      const maxValue = Array.isArray(limits.max) ? Math.max(...limits.max) : limits.max;
      const transform = buildTransform(ndims, limits, params);

      return {
        id: spec.id,
        domain: "real",
        ndims,
        toMax,
        minValue,
        maxValue,
        limits,
        theoreticalOptimum: spec.theoreticalOptimum,
        optimizationType,
        objectiveFunction: (point: number[]) => spec.func(transform(point)),
        preprocessFunction: (point: number[]) => point,
        repairFunction: (point: number[]) => point,
      };
    },
    evaluate(point: number[], params: Record<string, unknown> = {}): number {
      const ndims = spec.fixedDims ?? point.length;
      const limits = resolveLimits(ndims);
      const transform = buildTransform(ndims, limits, params);
      return spec.func(transform(point));
    },
  };
}
