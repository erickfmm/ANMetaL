import fs from "node:fs";
import path from "node:path";
import * as ANMetaL from "../dist/anmetal.esm.js";

interface BenchmarkCLIOptions {
  plugins: string[];
  problems: string[];
  seeds: number[];
  dimensions: number;
  shift: number;
  maxEvaluations: number;
  iterations: number;
  population: number;
  outDir: string;
}

function parseArgs(argv: string[]): BenchmarkCLIOptions {
  const map = new Map<string, string>();
  for (let i = 0; i < argv.length; i++) {
    if (argv[i].startsWith("--") && i + 1 < argv.length) {
      map.set(argv[i].slice(2), argv[++i]);
    }
  }
  const dateTag = new Date().toISOString().slice(0, 10);
  const seedsRaw = map.get("seeds") ?? "0,1,2,3,4,5,6,7,8,9";
  return {
    plugins: (map.get("plugins") ?? "de,lshade,cmaes,gwo,woa,sa,ga-real,random-search").split(","),
    problems: (map.get("problems") ?? "sphere,rosenbrock,rastrigrin,ackley,ellipsoid").split(","),
    seeds: seedsRaw.split(",").map(Number),
    dimensions: Number(map.get("dimensions") ?? 10),
    shift: Number(map.get("shift") ?? 0.2),
    maxEvaluations: Number(map.get("maxEvaluations") ?? 3000),
    iterations: Number(map.get("iterations") ?? 200),
    population: Number(map.get("population") ?? 30),
    outDir: map.get("out") ?? path.join("results", dateTag),
  };
}

function runBenchmark(opts: BenchmarkCLIOptions): void {
  fs.mkdirSync(opts.outDir, { recursive: true });
  const scoresMatrix: number[][] = [];
  const rows: string[] = [];

  rows.push(`# ANMetaL Benchmark Report`);
  rows.push("");
  rows.push(
    `- **Dimensions:** ${opts.dimensions} · **Shift:** ${opts.shift} · **Budget:** ${opts.maxEvaluations} evals · **Seeds:** ${opts.seeds.length}`
  );
  rows.push("");
  rows.push(`| Problem | Algorithm | Median | IQR | IQM | Mean Evals |`);
  rows.push(`|---|---|---:|---:|---:|---:|`);

  for (const probId of opts.problems) {
    const probPlugin = ANMetaL.plugins.getGoldStandard(probId);
    const problemMedians: number[] = [];

    for (const algoId of opts.plugins) {
      const algoPlugin = ANMetaL.plugins.getMetaheuristic(algoId);
      const runs: { seed: number; fitness: number; evaluations: number; history: unknown[] }[] = [];

      for (const seed of opts.seeds) {
        const prob = probPlugin.create(
          probPlugin.meta.dimensions === "n"
            ? { dimensions: opts.dimensions, shift: opts.shift }
            : { shift: opts.shift }
        );
        const res = algoPlugin.run(prob, {
          iterations: opts.iterations,
          population: opts.population,
          seed,
          maxEvaluations: opts.maxEvaluations,
        });
        runs.push({
          seed,
          fitness: res.fitness,
          evaluations: res.evaluations ?? 0,
          history: res.history ?? [],
        });
      }

      const fits = runs.map((r) => r.fitness);
      const evals = runs.map((r) => r.evaluations);
      const med = ANMetaL.median(fits);
      const spread = ANMetaL.iqr(fits);
      const trimmed = ANMetaL.iqm(fits);
      const meanEvals = evals.reduce((a, b) => a + b, 0) / evals.length;
      problemMedians.push(med);

      fs.writeFileSync(
        path.join(opts.outDir, `${algoId}_${probId}.json`),
        JSON.stringify({ algoId, probId, opts, median: med, iqr: spread, iqm: trimmed, runs }, null, 2)
      );

      rows.push(
        `| ${probId} | ${algoId} | ${med.toExponential(3)} | ${spread.toExponential(3)} | ${trimmed.toExponential(3)} | ${meanEvals.toFixed(0)} |`
      );
    }
    scoresMatrix.push(problemMedians);
  }

  const ranks = ANMetaL.friedmanRanks(scoresMatrix, false);
  rows.push("");
  rows.push("## Friedman Average Ranks (lower is better)");
  rows.push("");
  rows.push("| Algorithm | Average Rank |");
  rows.push("|---|---:|");
  opts.plugins
    .map((id, i) => ({ id, rank: ranks[i] }))
    .sort((a, b) => a.rank - b.rank)
    .forEach(({ id, rank }) => {
      rows.push(`| ${id} | ${rank.toFixed(2)} |`);
    });

  const mdPath = path.join(opts.outDir, "summary.md");
  fs.writeFileSync(mdPath, rows.join("\n") + "\n");
  console.log(`Benchmark complete. Summary written to ${mdPath}`);
}

const isMain =
  typeof process !== "undefined" &&
  process.argv[1] &&
  path.resolve(process.argv[1]) === path.resolve(new URL(import.meta.url).pathname);

if (isMain) {
  runBenchmark(parseArgs(process.argv.slice(2)));
}
