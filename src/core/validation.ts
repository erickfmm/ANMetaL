import type {
  AnyPlugin,
  GoldStandardInstance,
  GoldStandardPlugin,
  GoldStandardPluginImpl,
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
  PluginImpl,
  PluginMeta,
  PluginReference,
} from "./types";

const VALID_CATEGORIES = new Set(["metaheuristic", "optimizer", "gold_standard"]);
const VALID_DOMAINS = new Set(["real", "categorical", "scalar"]);
const VALID_REFERENCE_ROLES = new Set(["original", "source", "alternative", "related"]);
const DOI_PATTERN = /^10\.\d{4,9}\/\S+$/i;
const VALID_PARAM_TYPES = new Set([
  "integer",
  "float",
  "boolean",
  "string",
  "select",
  "array",
  "function",
  "matrix",
]);

export function validateLocalizedText(
  text: unknown,
  fieldPath: string
): asserts text is LocalizedText {
  if (!text || typeof text !== "object") {
    throw new Error(`Invalid localized text at "${fieldPath}": expected object with "en" and "es"`);
  }
  const obj = text as Record<string, unknown>;
  if (typeof obj.en !== "string" || obj.en.trim().length === 0) {
    throw new Error(`Missing or empty English ("en") text at "${fieldPath}"`);
  }
  if (typeof obj.es !== "string" || obj.es.trim().length === 0) {
    throw new Error(`Missing or empty Spanish ("es") text at "${fieldPath}"`);
  }
}

export function validateDoi(doi: unknown, fieldPath: string): asserts doi is string {
  if (typeof doi !== "string" || !DOI_PATTERN.test(doi)) {
    throw new Error(
      `Invalid DOI at "${fieldPath}": expected "10.<registrant>/<suffix>"`
    );
  }
}

export function validatePluginReferences(
  references: unknown,
  pluginId: string
): asserts references is PluginReference[] {
  if (!Array.isArray(references)) {
    throw new Error(`Plugin "${pluginId}" references must be an array`);
  }
  const seen = new Set<string>();
  for (let i = 0; i < references.length; i++) {
    const ref = references[i] as Record<string, unknown>;
    const fieldPath = `${pluginId}.references[${i}]`;
    if (!ref || typeof ref !== "object") {
      throw new Error(`Plugin "${pluginId}" reference[${i}] must be an object`);
    }
    validateDoi(ref.doi, `${fieldPath}.doi`);
    const key = ref.doi.toLowerCase();
    if (seen.has(key)) {
      throw new Error(
        `Plugin "${pluginId}" has duplicate reference DOI "${ref.doi}"`
      );
    }
    seen.add(key);
    if (typeof ref.role !== "string" || !VALID_REFERENCE_ROLES.has(ref.role)) {
      throw new Error(
        `Reference "${ref.doi}" has invalid role "${String(ref.role)}"`
      );
    }
    if (typeof ref.title !== "string" || ref.title.trim().length === 0) {
      throw new Error(`Reference "${ref.doi}" must have a non-empty string "title"`);
    }
    if (
      !Array.isArray(ref.authors) ||
      ref.authors.length === 0 ||
      !ref.authors.every(
        (author) => typeof author === "string" && author.trim().length > 0
      )
    ) {
      throw new Error(`Reference "${ref.doi}" must have a non-empty "authors" array`);
    }
    if (
      typeof ref.year !== "number" ||
      !Number.isInteger(ref.year) ||
      ref.year < 1
    ) {
      throw new Error(`Reference "${ref.doi}" must have an integer "year"`);
    }
    if (typeof ref.venue !== "string" || ref.venue.trim().length === 0) {
      throw new Error(`Reference "${ref.doi}" must have a non-empty string "venue"`);
    }
    if (ref.retracted !== undefined && typeof ref.retracted !== "boolean") {
      throw new Error(`Reference "${ref.doi}" "retracted" must be a boolean`);
    }
    if (ref.retracted === true) {
      validateDoi(ref.retractionDoi, `${fieldPath}.retractionDoi`);
      if ((ref.retractionDoi as string).toLowerCase() === key) {
        throw new Error(
          `Reference "${ref.doi}" retractionDoi must differ from its doi`
        );
      }
    } else if (ref.retractionDoi !== undefined) {
      validateDoi(ref.retractionDoi, `${fieldPath}.retractionDoi`);
    }
  }
}

export function validatePluginMeta(meta: unknown): asserts meta is PluginMeta {
  if (!meta || typeof meta !== "object") {
    throw new Error("Plugin meta.json must be a JSON object");
  }
  const m = meta as Record<string, unknown>;
  if (typeof m.id !== "string" || m.id.trim().length === 0) {
    throw new Error('Plugin meta.json must have a non-empty string "id"');
  }
  const id = m.id;
  if (typeof m.version !== "string" || m.version.trim().length === 0) {
    throw new Error(`Plugin "${id}" meta.json must have a non-empty string "version"`);
  }
  if (typeof m.category !== "string" || !VALID_CATEGORIES.has(m.category)) {
    throw new Error(
      `Plugin "${id}" meta.json has invalid category "${String(m.category)}"`
    );
  }
  if (typeof m.subcategory !== "string" || m.subcategory.trim().length === 0) {
    throw new Error(`Plugin "${id}" meta.json must have a non-empty string "subcategory"`);
  }
  if (typeof m.domain !== "string" || !VALID_DOMAINS.has(m.domain)) {
    throw new Error(`Plugin "${id}" meta.json has invalid domain "${String(m.domain)}"`);
  }
  if (typeof m.shortName !== "string" || m.shortName.trim().length === 0) {
    throw new Error(`Plugin "${id}" meta.json must have a non-empty string "shortName"`);
  }
  if (!Array.isArray(m.tags)) {
    throw new Error(`Plugin "${id}" meta.json must have a "tags" array`);
  }
  validateLocalizedText(m.name, `${id}.meta.name`);
  validateLocalizedText(m.description, `${id}.meta.description`);
  if (m.references !== undefined) {
    validatePluginReferences(m.references, id);
  }
}

export function validateParametersSchema(
  schema: unknown,
  pluginId = "unknown"
): asserts schema is ParametersSchema {
  if (!schema || typeof schema !== "object") {
    throw new Error(`Plugin "${pluginId}" parameters.json must be a JSON object`);
  }
  const s = schema as Record<string, unknown>;
  if (!Array.isArray(s.parameters)) {
    throw new Error(`Plugin "${pluginId}" parameters.json must have a "parameters" array`);
  }
  const seen = new Set<string>();
  for (let i = 0; i < s.parameters.length; i++) {
    const p = s.parameters[i] as Record<string, unknown>;
    if (!p || typeof p !== "object") {
      throw new Error(`Plugin "${pluginId}" parameter[${i}] must be an object`);
    }
    if (typeof p.name !== "string" || p.name.trim().length === 0) {
      throw new Error(`Plugin "${pluginId}" parameter[${i}] must have a non-empty "name"`);
    }
    if (seen.has(p.name)) {
      throw new Error(`Plugin "${pluginId}" has duplicate parameter "${p.name}"`);
    }
    seen.add(p.name);
    if (typeof p.type !== "string" || !VALID_PARAM_TYPES.has(p.type)) {
      throw new Error(
        `Plugin "${pluginId}" parameter "${p.name}" has invalid type "${String(p.type)}"`
      );
    }
    if (p.type === "select") {
      if (!Array.isArray(p.options) || p.options.length === 0) {
        throw new Error(
          `Plugin "${pluginId}" select parameter "${p.name}" must define a non-empty "options" array`
        );
      }
      const seenValues = new Set<string>();
      for (let oi = 0; oi < p.options.length; oi++) {
        const opt = p.options[oi] as Record<string, unknown>;
        if (!opt || typeof opt !== "object" || typeof opt.value !== "string" || opt.value.length === 0) {
          throw new Error(
            `Plugin "${pluginId}" parameter "${p.name}" option[${oi}] must have a non-empty string "value"`
          );
        }
        if (seenValues.has(opt.value)) {
          throw new Error(
            `Plugin "${pluginId}" parameter "${p.name}" has duplicate option value "${opt.value}"`
          );
        }
        seenValues.add(opt.value);
        validateLocalizedText(opt.label, `${pluginId}.parameters.${p.name}.options[${oi}].label`);
      }
    }
    validateLocalizedText(p.label, `${pluginId}.parameters.${p.name}.label`);
    validateLocalizedText(p.description, `${pluginId}.parameters.${p.name}.description`);
  }
}

export function getLocalizedText(text: LocalizedText, lang: string = "en"): string {
  if (lang && typeof text[lang] === "string" && text[lang].length > 0) {
    return text[lang];
  }
  return text.en ?? text.es ?? "";
}

export function resolveParameters(
  schema: ParametersSchema,
  provided: Record<string, unknown> = {}
): Record<string, unknown> {
  const resolved: Record<string, unknown> = { ...provided };
  for (const def of schema.parameters as ParameterDefinition[]) {
    const value = provided[def.name];
    if (value === undefined) {
      if (def.required && def.default === undefined) {
        throw new Error(`Missing required parameter "${def.name}"`);
      }
      if (def.default !== undefined) {
        resolved[def.name] = def.default;
      }
    } else {
      resolved[def.name] = value;
    }
  }
  return resolved;
}

export function normalizeProblemConfig(
  problem: MetaheuristicProblemConfig | GoldStandardInstance
): NormalizedMetaheuristicProblem {
  let minValue = problem.minValue;
  let maxValue = problem.maxValue;
  if (minValue === undefined && problem.limits) {
    minValue = Array.isArray(problem.limits.min)
      ? Math.min(...problem.limits.min)
      : problem.limits.min;
  }
  if (maxValue === undefined && problem.limits) {
    maxValue = Array.isArray(problem.limits.max)
      ? Math.max(...problem.limits.max)
      : problem.limits.max;
  }
  const resolvedMin = minValue ?? 0;
  const resolvedMax = maxValue ?? 1;
  const ndims = problem.ndims;

  let lower: number[];
  if (Array.isArray(problem.lower) && problem.lower.length === ndims) {
    lower = [...problem.lower];
  } else if (problem.limits && Array.isArray(problem.limits.min) && problem.limits.min.length === ndims) {
    lower = [...problem.limits.min];
  } else {
    lower = new Array(ndims).fill(resolvedMin);
  }

  let upper: number[];
  if (Array.isArray(problem.upper) && problem.upper.length === ndims) {
    upper = [...problem.upper];
  } else if (problem.limits && Array.isArray(problem.limits.max) && problem.limits.max.length === ndims) {
    upper = [...problem.limits.max];
  } else {
    upper = new Array(ndims).fill(resolvedMax);
  }

  return {
    ...(problem as Record<string, unknown>),
    minValue: resolvedMin,
    maxValue: resolvedMax,
    lower,
    upper,
    limits: problem.limits,
    categorics: problem.categorics,
    ndims,
    toMax: problem.toMax,
    objectiveFunction: (point: any[]) => problem.objectiveFunction(point),
    repairFunction: problem.repairFunction
      ? (point: any[]) => problem.repairFunction!(point)
      : (point: any[]) => point,
    preprocessFunction: problem.preprocessFunction
      ? (point: any[]) => problem.preprocessFunction!(point)
      : (point: any[]) => point,
  };
}

export function assemblePlugin(
  meta: PluginMeta,
  parameters: ParametersSchema,
  impl: PluginImpl
): AnyPlugin {
  validatePluginMeta(meta);
  validateParametersSchema(parameters, meta.id);

  if (meta.category === "metaheuristic") {
    const mhImpl = impl as MetaheuristicPluginImpl;
    if (typeof mhImpl.create !== "function") {
      throw new Error(`Metaheuristic plugin "${meta.id}" must export a create(problem) function`);
    }
    const plugin: MetaheuristicPlugin = {
      meta: meta as PluginMeta & { category: "metaheuristic" },
      parameters,
      create(problem: MetaheuristicProblemConfig | GoldStandardInstance): MetaheuristicInstance {
        const normalized = normalizeProblemConfig(problem);
        const raw = mhImpl.create(normalized);
        return {
          run(params?: Record<string, unknown>) {
            const resolved = resolveParameters(parameters, params);
            return raw.run(resolved);
          },
          runYielded(params?: Record<string, unknown>) {
            const resolved = resolveParameters(parameters, params);
            return raw.runYielded(resolved);
          },
        };
      },
      run(problem, params) {
        return plugin.create(problem).run(params);
      },
      runYielded(problem, params) {
        return plugin.create(problem).runYielded(params);
      },
    };
    return plugin;
  }

  if (meta.category === "optimizer") {
    const optImpl = impl as OptimizerPluginImpl;
    if (typeof optImpl.run !== "function") {
      throw new Error(`Optimizer plugin "${meta.id}" must export a run(params) function`);
    }
    const plugin: OptimizerPlugin = {
      meta: meta as PluginMeta & { category: "optimizer" },
      parameters,
      run(params: Record<string, unknown>): number {
        const resolved = resolveParameters(parameters, params);
        return optImpl.run(resolved);
      },
    };
    return plugin;
  }

  const gsImpl = impl as GoldStandardPluginImpl;
  if (typeof gsImpl.create !== "function") {
    throw new Error(`Gold standard plugin "${meta.id}" must export a create(params) function`);
  }
  const plugin: GoldStandardPlugin = {
    meta: meta as PluginMeta & { category: "gold_standard" },
    parameters,
    create(params?: Record<string, unknown>): GoldStandardInstance {
      const resolved = resolveParameters(parameters, params);
      return gsImpl.create(resolved);
    },
    evaluate(point: any[], params?: Record<string, unknown>): number | false {
      const resolved = resolveParameters(parameters, params);
      if (typeof gsImpl.evaluate === "function") {
        return gsImpl.evaluate(point, resolved);
      }
      return gsImpl.create(resolved).objectiveFunction(point);
    },
  };
  return plugin;
}
