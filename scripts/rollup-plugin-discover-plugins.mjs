import fs from "node:fs";
import path from "node:path";

const VIRTUAL_ID = "virtual:anmetal-plugins";
const RESOLVED_VIRTUAL_ID = "\0" + VIRTUAL_ID;

const VALID_CATEGORIES = new Set(["metaheuristic", "optimizer", "gold_standard"]);
const VALID_DOMAINS = new Set(["real", "categorical", "scalar"]);

function assertLocalized(obj, label) {
  if (!obj || typeof obj !== "object") {
    throw new Error(`[anmetal-discovery] Missing localized object at ${label}`);
  }
  if (typeof obj.en !== "string" || !obj.en.trim()) {
    throw new Error(`[anmetal-discovery] Missing English ("en") text at ${label}`);
  }
  if (typeof obj.es !== "string" || !obj.es.trim()) {
    throw new Error(`[anmetal-discovery] Missing Spanish ("es") text at ${label}`);
  }
}

function validateDiscoveredPackage(dir, meta, params) {
  if (!meta || typeof meta !== "object" || typeof meta.id !== "string" || !meta.id.trim()) {
    throw new Error(`[anmetal-discovery] Invalid meta.json in ${dir}: missing "id"`);
  }
  if (!VALID_CATEGORIES.has(meta.category)) {
    throw new Error(`[anmetal-discovery] Invalid category "${meta.category}" in ${dir}`);
  }
  if (!VALID_DOMAINS.has(meta.domain)) {
    throw new Error(`[anmetal-discovery] Invalid domain "${meta.domain}" in ${dir}`);
  }
  assertLocalized(meta.name, `${meta.id}.meta.name`);
  assertLocalized(meta.description, `${meta.id}.meta.description`);

  if (!params || typeof params !== "object" || !Array.isArray(params.parameters)) {
    throw new Error(`[anmetal-discovery] Invalid parameters.json in ${dir}: missing "parameters" array`);
  }
  for (const p of params.parameters) {
    if (!p || typeof p.name !== "string" || !p.name.trim()) {
      throw new Error(`[anmetal-discovery] Invalid parameter entry in ${dir}`);
    }
    assertLocalized(p.label, `${meta.id}.parameters.${p.name}.label`);
    assertLocalized(p.description, `${meta.id}.parameters.${p.name}.description`);
  }
}

function scanPluginDirectories(rootDir) {
  const discovered = [];

  function walk(dir) {
    if (!fs.existsSync(dir)) return;
    const entries = fs.readdirSync(dir, { withFileTypes: true });
    const files = new Set(entries.filter((e) => e.isFile()).map((e) => e.name));

    if (files.has("meta.json") && files.has("parameters.json") && files.has("index.ts")) {
      discovered.push(dir);
      return;
    }

    for (const entry of entries) {
      if (!entry.isDirectory()) continue;
      if (entry.name.startsWith(".") || entry.name === "node_modules") continue;
      walk(path.join(dir, entry.name));
    }
  }

  walk(rootDir);
  discovered.sort();
  return discovered;
}

export default function discoverAnmetalPlugins(options = {}) {
  const pluginsRoot = path.resolve(options.pluginsDir || "src/plugins");

  return {
    name: "anmetal-discover-plugins",

    resolveId(source) {
      if (source === VIRTUAL_ID) {
        return RESOLVED_VIRTUAL_ID;
      }
      return null;
    },

    load(id) {
      if (id !== RESOLVED_VIRTUAL_ID) {
        return null;
      }

      const dirs = scanPluginDirectories(pluginsRoot);
      const seenIds = new Set();
      const imports = [];
      const entries = [];

      dirs.forEach((dir, idx) => {
        const metaPath = path.join(dir, "meta.json");
        const paramsPath = path.join(dir, "parameters.json");
        const entryPath = path.join(dir, "index.ts");

        this.addWatchFile(metaPath);
        this.addWatchFile(paramsPath);
        this.addWatchFile(entryPath);

        const meta = JSON.parse(fs.readFileSync(metaPath, "utf8"));
        const params = JSON.parse(fs.readFileSync(paramsPath, "utf8"));
        validateDiscoveredPackage(dir, meta, params);

        if (seenIds.has(meta.id)) {
          throw new Error(`[anmetal-discovery] Duplicate plugin id "${meta.id}" found at ${dir}`);
        }
        seenIds.add(meta.id);

        const ident = `pluginImpl_${idx}`;
        const posixEntry = entryPath.split(path.sep).join("/");
        imports.push(`import ${ident} from ${JSON.stringify(posixEntry)};`);
        entries.push(
          `  { meta: ${JSON.stringify(meta)}, parameters: ${JSON.stringify(params)}, impl: ${ident} }`
        );
      });

      return [
        ...imports,
        `export const discoveredPluginPackages = [`,
        entries.join(",\n"),
        `];`,
      ].join("\n");
    },
  };
}
