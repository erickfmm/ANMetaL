import { discoveredPluginPackages } from "virtual:anmetal-plugins";
import type {
  AnyPlugin,
  GoldStandardPlugin,
  LocalizedPluginDescription,
  MetaheuristicPlugin,
  OptimizerPlugin,
  ParametersSchema,
  PluginFilter,
  PluginImpl,
  PluginMeta,
} from "./types";
import { assemblePlugin, getLocalizedText } from "./validation";

export interface PluginManagerOptions {
  autoDiscoverBuiltin?: boolean;
}

function runtimeImport(specifier: string): Promise<any> {
  return import(/* @vite-ignore */ specifier);
}

export class PluginManager {
  private _plugins: Map<string, AnyPlugin> = new Map();

  constructor(options: PluginManagerOptions = {}) {
    const { autoDiscoverBuiltin = true } = options;
    if (autoDiscoverBuiltin) {
      for (const pkg of discoveredPluginPackages) {
        const plugin = assemblePlugin(pkg.meta, pkg.parameters, pkg.impl);
        this._add(plugin);
      }
    }
  }

  private _add(plugin: AnyPlugin, overwrite = false): void {
    if (!overwrite && this._plugins.has(plugin.meta.id)) {
      throw new Error(`Duplicate plugin id "${plugin.meta.id}"`);
    }
    this._plugins.set(plugin.meta.id, plugin);
  }

  has(id: string): boolean {
    return this._plugins.has(id);
  }

  get(id: string): AnyPlugin {
    const plugin = this._plugins.get(id);
    if (!plugin) {
      throw new Error(`Plugin "${id}" not found`);
    }
    return plugin;
  }

  getMetaheuristic(id: string): MetaheuristicPlugin {
    const plugin = this.get(id);
    if (plugin.meta.category !== "metaheuristic") {
      throw new Error(`Plugin "${id}" is not a metaheuristic (found "${plugin.meta.category}")`);
    }
    return plugin as MetaheuristicPlugin;
  }

  getOptimizer(id: string): OptimizerPlugin {
    const plugin = this.get(id);
    if (plugin.meta.category !== "optimizer") {
      throw new Error(`Plugin "${id}" is not an optimizer (found "${plugin.meta.category}")`);
    }
    return plugin as OptimizerPlugin;
  }

  getGoldStandard(id: string): GoldStandardPlugin {
    const plugin = this.get(id);
    if (plugin.meta.category !== "gold_standard") {
      throw new Error(`Plugin "${id}" is not a gold standard problem (found "${plugin.meta.category}")`);
    }
    return plugin as GoldStandardPlugin;
  }

  getMeta(id: string): PluginMeta {
    return this.get(id).meta;
  }

  getParameters(id: string): ParametersSchema {
    return this.get(id).parameters;
  }

  list(filter?: PluginFilter): AnyPlugin[] {
    let items = Array.from(this._plugins.values());
    if (!filter) return items;
    if (filter.category !== undefined) {
      items = items.filter((p) => p.meta.category === filter.category);
    }
    if (filter.subcategory !== undefined) {
      items = items.filter((p) => p.meta.subcategory === filter.subcategory);
    }
    if (filter.domain !== undefined) {
      items = items.filter((p) => p.meta.domain === filter.domain);
    }
    if (filter.dimensions !== undefined) {
      items = items.filter((p) => p.meta.dimensions === filter.dimensions);
    }
    if (filter.tag !== undefined) {
      const tag = filter.tag;
      items = items.filter((p) => p.meta.tags.includes(tag));
    }
    return items;
  }

  listMetaheuristics(filter?: Omit<PluginFilter, "category">): MetaheuristicPlugin[] {
    return this.list({ ...filter, category: "metaheuristic" }) as MetaheuristicPlugin[];
  }

  listOptimizers(filter?: Omit<PluginFilter, "category">): OptimizerPlugin[] {
    return this.list({ ...filter, category: "optimizer" }) as OptimizerPlugin[];
  }

  listGoldStandards(filter?: Omit<PluginFilter, "category">): GoldStandardPlugin[] {
    return this.list({ ...filter, category: "gold_standard" }) as GoldStandardPlugin[];
  }

  ids(filter?: PluginFilter): string[] {
    return this.list(filter).map((p) => p.meta.id);
  }

  describe(id: string, lang: string = "en"): LocalizedPluginDescription {
    const plugin = this.get(id);
    return {
      id: plugin.meta.id,
      version: plugin.meta.version,
      category: plugin.meta.category,
      subcategory: plugin.meta.subcategory,
      domain: plugin.meta.domain,
      name: getLocalizedText(plugin.meta.name, lang),
      shortName: plugin.meta.shortName,
      description: getLocalizedText(plugin.meta.description, lang),
      tags: [...plugin.meta.tags],
      references: (plugin.meta.references ?? []).map((ref) => ({
        ...ref,
        authors: [...ref.authors],
      })),
      parameters: plugin.parameters.parameters.map((p) => ({
        name: p.name,
        type: p.type,
        default: p.default,
        min: p.min,
        max: p.max,
        step: p.step,
        nullable: p.nullable,
        required: p.required,
        options: p.options
          ? p.options.map((o) => ({
              value: o.value,
              label: getLocalizedText(o.label, lang),
            }))
          : undefined,
        group: p.group,
        label: getLocalizedText(p.label, lang),
        description: getLocalizedText(p.description, lang),
      })),
    };
  }

  /**
   * Proactively discovers plugin packages from a filesystem directory at runtime (Node.js).
   * Any subdirectory containing `meta.json` and `parameters.json` (plus an entry module)
   * is automatically loaded, validated, and registered without manual facade registration.
   */
  async discoverFromDirectory(
    directoryPath: string,
    options: { overwrite?: boolean } = {}
  ): Promise<AnyPlugin[]> {
    const proc = (globalThis as Record<string, any>).process;
    const isNode =
      typeof proc !== "undefined" &&
      typeof proc.versions === "object" &&
      Boolean(proc.versions?.node);
    if (!isNode) {
      throw new Error(
        "discoverFromDirectory() is only available in Node.js runtime environments"
      );
    }

    const fs = await runtimeImport("node:fs/promises");
    const path = await runtimeImport("node:path");
    const url = await runtimeImport("node:url");

    const foundDirs: string[] = [];

    async function walk(dir: string): Promise<void> {
      const entries = await fs.readdir(dir, { withFileTypes: true });
      const fileNames = new Set(
        entries.filter((e: any) => e.isFile()).map((e: any) => e.name)
      );

      if (fileNames.has("meta.json") && fileNames.has("parameters.json")) {
        foundDirs.push(dir);
        return;
      }

      for (const entry of entries) {
        if (!entry.isDirectory()) continue;
        if (entry.name.startsWith(".") || entry.name === "node_modules") continue;
        await walk(path.join(dir, entry.name));
      }
    }

    await walk(path.resolve(directoryPath));
    foundDirs.sort();

    const loaded: AnyPlugin[] = [];
    for (const pluginDir of foundDirs) {
      const metaRaw = await fs.readFile(path.join(pluginDir, "meta.json"), "utf8");
      const paramsRaw = await fs.readFile(
        path.join(pluginDir, "parameters.json"),
        "utf8"
      );
      const meta = JSON.parse(metaRaw) as PluginMeta;
      const parameters = JSON.parse(paramsRaw) as ParametersSchema;

      let entryFile: string | null = null;
      try {
        const pkgRaw = await fs.readFile(path.join(pluginDir, "package.json"), "utf8");
        const pkgJson = JSON.parse(pkgRaw);
        const pkgEntry = pkgJson.module || pkgJson.main;
        if (typeof pkgEntry === "string") {
          entryFile = path.resolve(pluginDir, pkgEntry);
        }
      } catch {
        // package.json is optional
      }

      if (!entryFile) {
        for (const candidate of ["index.mjs", "index.js", "index.cjs", "index.ts"]) {
          const full = path.join(pluginDir, candidate);
          try {
            await fs.access(full);
            entryFile = full;
            break;
          } catch {
            // continue checking candidates
          }
        }
      }

      if (!entryFile) {
        throw new Error(
          `Plugin package at "${pluginDir}" has meta.json & parameters.json but no entry module (index.mjs / index.js / package.json main)`
        );
      }

      const mod = await runtimeImport(url.pathToFileURL(entryFile).href);
      const impl = (mod.default ?? mod.plugin ?? mod) as PluginImpl;
      const plugin = assemblePlugin(meta, parameters, impl);
      this._add(plugin, options.overwrite ?? false);
      loaded.push(plugin);
    }

    return loaded;
  }
}

export function createPluginManager(options?: PluginManagerOptions): PluginManager {
  return new PluginManager(options);
}

export const plugins: PluginManager = new PluginManager();
