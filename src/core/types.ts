export interface LocalizedText {
  en: string;
  es: string;
  [lang: string]: string;
}

export type PluginCategory = "metaheuristic" | "optimizer" | "gold_standard";
export type PluginDomain = "real" | "categorical" | "scalar";
export type ParameterType =
  | "integer"
  | "float"
  | "boolean"
  | "string"
  | "select"
  | "array"
  | "function"
  | "matrix";

export interface ParameterOption {
  value: string;
  label: LocalizedText;
}

export interface ParameterDefinition {
  name: string;
  type: ParameterType;
  default?: unknown;
  min?: number;
  max?: number;
  step?: number;
  nullable?: boolean;
  required?: boolean;
  options?: ParameterOption[];
  group?: "common" | "algorithm" | "problem";
  label: LocalizedText;
  description: LocalizedText;
}

export interface ParametersSchema {
  parameters: ParameterDefinition[];
}

export interface PluginLimits {
  min: number | number[];
  max: number | number[];
}

export type PluginReferenceRole = "original" | "source" | "alternative" | "related";

export interface PluginReference {
  doi: string;
  role: PluginReferenceRole;
  title: string;
  authors: string[];
  year: number;
  venue: string;
  retracted?: boolean;
  retractionDoi?: string;
}

export interface PluginMeta {
  id: string;
  version: string;
  category: PluginCategory;
  subcategory: string;
  domain: PluginDomain;
  name: LocalizedText;
  shortName: string;
  description: LocalizedText;
  tags: string[];
  references?: PluginReference[];
  author?: string;
  dimensions?: number | "n";
  optimizationType?: "min" | "max";
  theoreticalOptimum?: number | null;
  defaultLimits?: PluginLimits | null;
  supportsYielded?: boolean;
  hasLeap?: boolean;
}

export type SolutionRepresentation = "real" | "binary" | "permutation" | "categorical";

export type YieldResult = {
  iteration: number;
  bestFitness: number;
  bestBinPoint: any[];
  points: any[][];
  fitnesses: number[];
  evaluations?: number;
};

export type RunHistoryEntry = {
  iteration: number;
  bestFitness: number;
  evaluations?: number;
};

export type RunStats = {
  evaluations: number;
  iterations: number;
};

export type RunResult = {
  fitness: number;
  point: any[];
  evaluations?: number;
  history?: RunHistoryEntry[];
  stats?: RunStats;
  niches?: { point: any[]; fitness: number }[];
};

export interface MetaheuristicProblemConfig {
  minValue?: number;
  maxValue?: number;
  lower?: number[];
  upper?: number[];
  limits?: PluginLimits;
  categorics?: (number | string)[][];
  ndims: number;
  toMax: boolean;
  representation?: SolutionRepresentation;
  distances?: number[][];
  weights?: number[][];
  objectiveFunction: (point: any[]) => number | false;
  repairFunction?: (point: any[]) => any[];
  preprocessFunction?: (point: any[]) => any[];
  [key: string]: unknown;
}

export interface NormalizedMetaheuristicProblem {
  minValue: number;
  maxValue: number;
  lower: number[];
  upper: number[];
  limits?: PluginLimits;
  categorics?: (number | string)[][];
  ndims: number;
  toMax: boolean;
  representation?: SolutionRepresentation;
  distances?: number[][];
  weights?: number[][];
  objectiveFunction: (point: any[]) => number | false;
  repairFunction: (point: any[]) => any[];
  preprocessFunction: (point: any[]) => any[];
  [key: string]: unknown;
}

export interface GoldStandardInstance {
  readonly id: string;
  readonly domain: PluginDomain;
  readonly ndims: number;
  readonly toMax: boolean;
  readonly minValue?: number;
  readonly maxValue?: number;
  readonly limits?: PluginLimits;
  readonly theoreticalOptimum?: number | null;
  readonly optimizationType: "min" | "max";
  readonly categorics?: (number | string)[][];
  objectiveFunction(point: any[]): number | false;
  preprocessFunction(point: any[]): any[];
  repairFunction(point: any[]): any[];
  isValid?(point: any[]): boolean;
  [key: string]: any;
}

export interface MetaheuristicInstance {
  run(params?: Record<string, unknown>): RunResult;
  runYielded(params?: Record<string, unknown>): Generator<YieldResult>;
}

export interface BasePlugin {
  readonly meta: PluginMeta;
  readonly parameters: ParametersSchema;
}

export interface MetaheuristicPlugin extends BasePlugin {
  readonly meta: PluginMeta & { category: "metaheuristic" };
  create(
    problem: MetaheuristicProblemConfig | GoldStandardInstance
  ): MetaheuristicInstance;
  run(
    problem: MetaheuristicProblemConfig | GoldStandardInstance,
    params?: Record<string, unknown>
  ): RunResult;
  runYielded(
    problem: MetaheuristicProblemConfig | GoldStandardInstance,
    params?: Record<string, unknown>
  ): Generator<YieldResult>;
}

export interface OptimizerPlugin extends BasePlugin {
  readonly meta: PluginMeta & { category: "optimizer" };
  run(params: Record<string, unknown>): number;
}

export interface GoldStandardPlugin extends BasePlugin {
  readonly meta: PluginMeta & { category: "gold_standard" };
  create(params?: Record<string, unknown>): GoldStandardInstance;
  evaluate(point: any[], params?: Record<string, unknown>): number | false;
}

export type AnyPlugin =
  | MetaheuristicPlugin
  | OptimizerPlugin
  | GoldStandardPlugin;

export interface MetaheuristicPluginImpl {
  create(problem: NormalizedMetaheuristicProblem): MetaheuristicInstance;
}

export interface OptimizerPluginImpl {
  run(params: Record<string, unknown>): number;
}

export interface GoldStandardPluginImpl {
  create(params: Record<string, unknown>): GoldStandardInstance;
  evaluate?(point: any[], params: Record<string, unknown>): number | false;
}

export type PluginImpl =
  | MetaheuristicPluginImpl
  | OptimizerPluginImpl
  | GoldStandardPluginImpl;

export interface PluginFilter {
  category?: PluginCategory;
  subcategory?: string;
  domain?: PluginDomain;
  dimensions?: number | "n";
  tag?: string;
}

export interface LocalizedParameterOption {
  value: string;
  label: string;
}

export interface LocalizedParameterDescription {
  name: string;
  type: ParameterType;
  default?: unknown;
  min?: number;
  max?: number;
  step?: number;
  nullable?: boolean;
  required?: boolean;
  options?: LocalizedParameterOption[];
  group?: "common" | "algorithm" | "problem";
  label: string;
  description: string;
}

export interface LocalizedPluginDescription {
  id: string;
  version: string;
  category: PluginCategory;
  subcategory: string;
  domain: PluginDomain;
  name: string;
  shortName: string;
  description: string;
  tags: string[];
  references: PluginReference[];
  parameters: LocalizedParameterDescription[];
}
