export { PluginManager, createPluginManager, plugins } from "./core/PluginManager";
export type { PluginManagerOptions } from "./core/PluginManager";

export {
  assemblePlugin,
  getLocalizedText,
  normalizeProblemConfig,
  resolveParameters,
  validateDoi,
  validateLocalizedText,
  validateParametersSchema,
  validatePluginMeta,
  validatePluginReferences,
} from "./core/validation";

export type {
  AnyPlugin,
  BasePlugin,
  GoldStandardInstance,
  GoldStandardPlugin,
  GoldStandardPluginImpl,
  LocalizedParameterDescription,
  LocalizedPluginDescription,
  LocalizedText,
  MetaheuristicInstance,
  MetaheuristicPlugin,
  MetaheuristicPluginImpl,
  MetaheuristicProblemConfig,
  NormalizedMetaheuristicProblem,
  OptimizerPlugin,
  OptimizerPluginImpl,
  ParameterDefinition,
  ParametersSchema,
  ParameterType,
  PluginCategory,
  PluginDomain,
  PluginFilter,
  PluginImpl,
  PluginLimits,
  PluginMeta,
  PluginReference,
  PluginReferenceRole,
  RunResult,
  YieldResult,
} from "./core/types";

export { IMetaheuristic } from "./core/IMetaheuristic";
export { SolutionBasic, SolutionWithId, SolutionParticle } from "./core/ISolution";
export { IProblem } from "./core/IProblem";

export { SeededRandom } from "./utils/random";
export { nsphereToCartesian, distance, distanceSquared, distanceTaxicab } from "./utils/pointsUtils";
export { sShape1, sShape2, sShape3, sShape4, vShape1, vShape2, vShape3, vShape4, erf } from "./utils/binarizationFloat";
export { standard, complement, staticProbability, elitist } from "./utils/binarizationStrategy";
