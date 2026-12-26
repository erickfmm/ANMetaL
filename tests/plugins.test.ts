import { describe, it, expect } from "vitest";
import fs from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import * as ANMetaL from "anmetal";

describe("Proactive Plugin Discovery & Metadata", () => {
  it("proactively discovers all 147 built-in plugins without manual facade exports", () => {
    const all = ANMetaL.plugins.list();
    expect(all.length).toBe(147);
    expect(ANMetaL.plugins.listMetaheuristics().length).toBe(58);
    expect(ANMetaL.plugins.listOptimizers().length).toBe(11);
    expect(ANMetaL.plugins.listGoldStandards().length).toBe(78);

    // Pure plugin-only API: legacy direct classes/functions are removed
    const api = ANMetaL as Record<string, unknown>;
    expect(api.PSOMH_Real).toBeUndefined();
    expect(api.Goldsteinprice).toBeUndefined();
    expect(api.eulerMethod).toBeUndefined();
    expect(api.newtonMethod).toBeUndefined();
    expect(api.KnapsackCategorical).toBeUndefined();
  });

  it("ensures every discovered plugin has valid meta.json and parameters.json with English and Spanish descriptions", () => {
    for (const plugin of ANMetaL.plugins.list()) {
      expect(() => ANMetaL.validatePluginMeta(plugin.meta)).not.toThrow();
      expect(() =>
        ANMetaL.validateParametersSchema(plugin.parameters, plugin.meta.id)
      ).not.toThrow();

      expect(plugin.meta.name.en.trim().length).toBeGreaterThan(0);
      expect(plugin.meta.name.es.trim().length).toBeGreaterThan(0);
      expect(plugin.meta.description.en.trim().length).toBeGreaterThan(0);
      expect(plugin.meta.description.es.trim().length).toBeGreaterThan(0);

      for (const param of plugin.parameters.parameters) {
        expect(param.label.en.trim().length).toBeGreaterThan(0);
        expect(param.label.es.trim().length).toBeGreaterThan(0);
        expect(param.description.en.trim().length).toBeGreaterThan(0);
        expect(param.description.es.trim().length).toBeGreaterThan(0);
      }

      const descEn = ANMetaL.plugins.describe(plugin.meta.id, "en");
      const descEs = ANMetaL.plugins.describe(plugin.meta.id, "es");
      expect(descEn.name).toBe(plugin.meta.name.en);
      expect(descEs.name).toBe(plugin.meta.name.es);
      expect(descEn.description).toBe(plugin.meta.description.en);
      expect(descEs.description).toBe(plugin.meta.description.es);
    }
  });

  it("declares references with valid DOIs for every plugin that has a publication", () => {
    const all = ANMetaL.plugins.list();
    const withRefs = all.filter(
      (plugin) => plugin.meta.references && plugin.meta.references.length > 0
    );
    expect(withRefs.length).toBe(144);

    const retracted = all.filter((plugin) =>
      (plugin.meta.references ?? []).some((ref) => ref.retracted === true)
    );
    expect(retracted.map((p) => p.meta.id).sort()).toEqual([
      "griewank",
      "michalewicz",
      "penalty",
      "quartic",
      "rastrigrin",
      "rosenbrock",
      "schwefel",
      "sphere",
      "sumsquares",
    ]);

    for (const plugin of all) {
      for (const ref of plugin.meta.references ?? []) {
        expect(ref.doi).toMatch(/^10\.\d{4,9}\/\S+$/);
        expect(["original", "source", "alternative", "related"]).toContain(ref.role);
        expect(ref.authors.length).toBeGreaterThan(0);
        if (ref.retracted) {
          expect(ref.retractionDoi).toMatch(/^10\.\d{4,9}\/\S+$/);
        }
      }
    }
  });

  it("exposes references through describe() as a defensive copy", () => {
    const descEn = ANMetaL.plugins.describe("rosenbrock", "en");
    expect(descEn.references).toHaveLength(2);
    expect(descEn.references[0]).toMatchObject({
      doi: "10.1007/s00521-018-3512-3",
      role: "source",
      retracted: true,
      retractionDoi: "10.1007/s00521-024-10078-5",
    });
    expect(descEn.references[1]).toMatchObject({
      doi: "10.1093/comjnl/3.3.175",
      role: "original",
      authors: ["H. H. Rosenbrock"],
    });

    descEn.references[1].authors.push("Mutated");
    expect(ANMetaL.plugins.describe("rosenbrock", "en").references[1].authors).toEqual([
      "H. H. Rosenbrock",
    ]);
    expect(ANMetaL.plugins.describe("greedy", "en").references).toEqual([]);
  });

  it("rejects malformed DOIs, invalid roles, unflagged retractions, and duplicate DOIs", () => {
    const base = {
      id: "bad-ref-plugin",
      version: "1.0.0",
      category: "optimizer",
      subcategory: "test",
      domain: "scalar",
      shortName: "BadRef",
      name: { en: "Bad Ref", es: "Ref Mala" },
      description: { en: "Bad reference", es: "Referencia mala" },
      tags: [],
    };
    const ref = {
      doi: "10.1000/xyz123",
      role: "original",
      title: "Some paper",
      authors: ["A. Author"],
      year: 2020,
      venue: "Some Journal",
    };

    expect(() => ANMetaL.validatePluginMeta({ ...base, references: [ref] })).not.toThrow();
    expect(() =>
      ANMetaL.validatePluginMeta({ ...base, references: [{ ...ref, doi: "not-a-doi" }] })
    ).toThrow(/Invalid DOI/);
    expect(() =>
      ANMetaL.validatePluginMeta({ ...base, references: [{ ...ref, role: "citation" }] })
    ).toThrow(/invalid role/);
    expect(() =>
      ANMetaL.validatePluginMeta({ ...base, references: [{ ...ref, retracted: true }] })
    ).toThrow(/retractionDoi/);
    expect(() =>
      ANMetaL.validatePluginMeta({
        ...base,
        references: [ref, { ...ref, doi: ref.doi.toUpperCase() }],
      })
    ).toThrow(/duplicate reference DOI/);
  });

  it("supports filtering plugins by category, subcategory, domain, dimensions, and tag", () => {
    const realMhs = ANMetaL.plugins.listMetaheuristics({ domain: "real" });
    expect(realMhs.length).toBe(52);

    const catMhs = ANMetaL.plugins.listMetaheuristics({ domain: "categorical" });
    expect(catMhs.length).toBe(6);

    const twoD = ANMetaL.plugins.listGoldStandards({ domain: "real", dimensions: 2 });
    expect(twoD.length).toBe(20);

    const npHardReal = ANMetaL.plugins.listGoldStandards({ subcategory: "nphard-real" });
    expect(npHardReal.length).toBe(10);

    const leapAlgos = ANMetaL.plugins.listMetaheuristics({ tag: "leap" });
    expect(leapAlgos.length).toBe(10);
  });

  it("validates select parameter options with English and Spanish labels", () => {
    const descEn = ANMetaL.plugins.describe("de", "en");
    const descEs = ANMetaL.plugins.describe("de", "es");
    const stratEn = descEn.parameters.find((p) => p.name === "strategy");
    const stratEs = descEs.parameters.find((p) => p.name === "strategy");
    expect(stratEn?.type).toBe("select");
    expect(stratEn?.options?.length).toBe(5);
    expect(stratEs?.options?.length).toBe(5);

    expect(() =>
      ANMetaL.validateParametersSchema(
        {
          parameters: [
            {
              name: "mode",
              type: "select",
              options: [],
              label: { en: "Mode", es: "Modo" },
              description: { en: "Mode", es: "Modo" },
            },
          ],
        },
        "bad-select"
      )
    ).toThrow(/non-empty "options"/);
  });

  it("rejects plugins missing Spanish or English descriptions during validation", () => {
    expect(() =>
      ANMetaL.validatePluginMeta({
        id: "bad-plugin",
        version: "1.0.0",
        category: "optimizer",
        subcategory: "test",
        domain: "scalar",
        shortName: "Bad",
        name: { en: "Only English" },
        description: { en: "Only English" },
        tags: [],
      })
    ).toThrow(/Spanish/);

    expect(() =>
      ANMetaL.validateParametersSchema(
        {
          parameters: [
            {
              name: "alpha",
              type: "float",
              label: { en: "Alpha", es: "Alfa" },
              description: { es: "Solo español" },
            },
          ],
        },
        "bad-params"
      )
    ).toThrow(/English/);
  });

  it("proactively discovers external plugin packages at runtime via discoverFromDirectory()", async () => {
    const tmpRoot = await fs.mkdtemp(path.join(os.tmpdir(), "anmetal-plugin-test-"));
    try {
      const pluginDir = path.join(tmpRoot, "custom-quadratic");
      await fs.mkdir(pluginDir, { recursive: true });

      await fs.writeFile(
        path.join(pluginDir, "meta.json"),
        JSON.stringify({
          id: "custom-quadratic",
          version: "1.0.0",
          category: "gold_standard",
          subcategory: "nonlinear-1d",
          domain: "real",
          shortName: "CustomQuad",
          name: {
            en: "Custom Quadratic Benchmark",
            es: "Benchmark Cuadrático Personalizado",
          },
          description: {
            en: "Runtime-discovered shifted quadratic f(x) = (x - shift)^2.",
            es: "Cuadrática desplazada descubierta en tiempo de ejecución f(x) = (x - shift)^2.",
          },
          tags: ["custom", "runtime"],
          dimensions: 1,
          optimizationType: "min",
          theoreticalOptimum: 0,
          defaultLimits: { min: -10, max: 10 },
        })
      );

      await fs.writeFile(
        path.join(pluginDir, "parameters.json"),
        JSON.stringify({
          parameters: [
            {
              name: "shift",
              type: "float",
              default: 3,
              group: "problem",
              label: { en: "Shift", "es": "Desplazamiento" },
              description: {
                en: "Location of the global minimum.",
                es: "Ubicación del mínimo global.",
              },
            },
          ],
        })
      );

      await fs.writeFile(
        path.join(pluginDir, "index.mjs"),
        `export default {
          create(params) {
            const shift = Number(params.shift ?? 3);
            return {
              id: "custom-quadratic",
              domain: "real",
              ndims: 1,
              toMax: false,
              optimizationType: "min",
              theoreticalOptimum: 0,
              minValue: -10,
              maxValue: 10,
              limits: { min: -10, max: 10 },
              objectiveFunction: (p) => Math.pow(p[0] - shift, 2),
              preprocessFunction: (p) => p,
              repairFunction: (p) => p,
            };
          }
        };`
      );

      const isolatedManager = ANMetaL.createPluginManager({ autoDiscoverBuiltin: false });
      expect(isolatedManager.list().length).toBe(0);

      const discovered = await isolatedManager.discoverFromDirectory(tmpRoot);
      expect(discovered.length).toBe(1);
      expect(isolatedManager.has("custom-quadratic")).toBe(true);

      const gs = isolatedManager.getGoldStandard("custom-quadratic");
      expect(gs.evaluate([3])).toBe(0);
      expect(gs.evaluate([5], { shift: 2 })).toBe(9);
      expect(isolatedManager.describe("custom-quadratic", "es").name).toBe(
        "Benchmark Cuadrático Personalizado"
      );
    } finally {
      await fs.rm(tmpRoot, { recursive: true, force: true });
    }
  });
});
