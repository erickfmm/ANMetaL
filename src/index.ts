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
  LocalizedParameterOption,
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
  ParameterOption,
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
  RunHistoryEntry,
  RunResult,
  RunStats,
  SolutionRepresentation,
  YieldResult,
} from "./core/types";

export { IMetaheuristic, CanonicalMetaheuristic } from "./core/IMetaheuristic";
export type { CanonicalOptions } from "./core/IMetaheuristic";
export { SolutionBasic, SolutionWithId, SolutionParticle } from "./core/ISolution";
export { IProblem } from "./core/IProblem";
export { PermutationProblemBase } from "./core/PermutationProblemBase";
export { StagnationDetector, LEAP_PARAMETERS, LEAP_TAGS } from "./core/leap";
export type { LeapOptions } from "./core/leap";

export { SeededRandom } from "./utils/random";
export { nextCauchy, nextExponential, nextIntInclusive, pickDistinct } from "./utils/rngExtras";
export { gammaLn, levySigma, levyStep, levyFlightArray } from "./utils/levy";
export {
  clampPoint,
  reflectPoint,
  midpointRepair,
  resampleOutOfBounds,
  isInsideBounds,
  penalizedFitness,
} from "./utils/bounds";
export {
  isBetterFitness,
  bestIndex,
  worstIndex,
  tournamentSelect,
  rankSelect,
  susSelect,
  truncate,
} from "./utils/selection";
export { sbx, blxAlpha, uniformCrossover, arithmeticCrossover } from "./utils/crossover";
export {
  polynomialMutation,
  gaussianMutation,
  cauchyMutation,
  nonUniformMutation,
} from "./utils/mutation";
export {
  isPermutationProblem,
  isBinaryProblem,
  repairPermutation,
  argsortPermutation,
  oxCrossover,
  pmxCrossover,
  cxCrossover,
  erxCrossover,
  swapMutation,
  insertMutation,
  inversionMutation,
  scrambleMutation,
  twoOptPass,
} from "./utils/permutation";
export {
  hookeJeeves,
  stochasticHillClimb,
  solisWets,
  nelderMeadRun,
} from "./utils/localSearch";
export {
  symmetricEigenDecomposition,
  cholesky,
  matVec,
  matTransposeVec,
  sampleMultivariateNormal,
  outer,
  addScaled,
  randomRotationMatrix,
} from "./utils/linalg";
export { latinHypercube, halton } from "./utils/samplers";
export { ringNeighbours, randomNeighbours, gridNeighbours } from "./utils/neighbourhoods";
export {
  median,
  quantile,
  iqr,
  iqm,
  wilcoxonSignedRank,
  holmCorrection,
  friedmanRanks,
} from "./utils/stats";
export { nsphereToCartesian, distance, distanceSquared, distanceTaxicab } from "./utils/pointsUtils";
export {
  sShape1,
  sShape2,
  sShape3,
  sShape4,
  vShape1,
  vShape2,
  vShape3,
  vShape4,
  erf,
} from "./utils/binarizationFloat";
export { standard, complement, staticProbability, elitist } from "./utils/binarizationStrategy";
