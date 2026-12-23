import type { GoldStandardInstance, GoldStandardPluginImpl, PluginLimits } from "./types";

export interface NonlinearBenchmarkSpec {
  id: string;
  fixedDims?: number;
  limits: PluginLimits;
  theoreticalOptimum: number;
  optimizationType?: "min" | "max";
  func: (x: number[]) => number;
}

export function createNonlinearBenchmarkImpl(spec: NonlinearBenchmarkSpec): GoldStandardPluginImpl {
  const optimizationType = spec.optimizationType ?? "min";
  const toMax = optimizationType === "max";
  const minValue = Array.isArray(spec.limits.min)
    ? Math.min(...spec.limits.min)
    : spec.limits.min;
  const maxValue = Array.isArray(spec.limits.max)
    ? Math.max(...spec.limits.max)
    : spec.limits.max;

  return {
    create(params: Record<string, unknown> = {}): GoldStandardInstance {
      const ndims = spec.fixedDims ?? Number(params.dimensions ?? 2);
      const limits: PluginLimits = {
        min: Array.isArray(spec.limits.min) ? [...spec.limits.min] : spec.limits.min,
        max: Array.isArray(spec.limits.max) ? [...spec.limits.max] : spec.limits.max,
      };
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
        objectiveFunction: (point: number[]) => spec.func(point),
        preprocessFunction: (point: number[]) => point,
        repairFunction: (point: number[]) => point,
      };
    },
    evaluate(point: number[]): number {
      return spec.func(point);
    },
  };
}
