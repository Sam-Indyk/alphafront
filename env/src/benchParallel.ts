/**
 * Runs the single-game benchmark in K processes at once, for several K, to
 * see how engine throughput scales with cores on this machine.
 *
 *   af env/src/benchParallel.ts [--workers 1,4,8,16] [bench.ts flags...]
 *
 * Each worker plays its own game (seed = worker index). The aggregate is the
 * sum of the workers' own ticks/s, measured while all of them were running.
 */
import { spawn } from "node:child_process";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { OPENFRONT_ROOT } from "./maps";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const TSX = path.join(OPENFRONT_ROOT, "node_modules/tsx/dist/cli.mjs");
const TSCONFIG = path.join(HERE, "../tsconfig.json");
const BENCH = path.join(HERE, "bench.ts");

interface WorkerResult {
  ticksPerSec: number;
  gameTicks: number;
  rssMB: number;
  wallMs: number;
}

function runWorker(seed: number, benchArgs: string[]): Promise<WorkerResult> {
  return new Promise((resolve, reject) => {
    const child = spawn(
      process.execPath,
      [TSX, "--tsconfig", TSCONFIG, BENCH, ...benchArgs, "--seed", String(seed), "--json"],
      { stdio: ["ignore", "pipe", "pipe"] },
    );
    let out = "";
    let err = "";
    child.stdout.on("data", (d) => (out += d));
    child.stderr.on("data", (d) => (err += d));
    child.on("error", reject);
    child.on("close", (code) => {
      const line = out.trim().split("\n").pop() ?? "";
      if (code !== 0 || !line.startsWith("{")) {
        reject(new Error(`worker ${seed} failed (exit ${code}): ${err.slice(-400)}`));
        return;
      }
      resolve(JSON.parse(line) as WorkerResult);
    });
  });
}

async function main(): Promise<void> {
  const argv = process.argv.slice(2);
  let counts = [1, 4, 8, 16];
  const benchArgs: string[] = [];
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === "--workers") {
      counts = argv[++i].split(",").map((v) => parseInt(v, 10));
    } else {
      benchArgs.push(argv[i]);
    }
  }

  console.log(
    `${os.cpus()[0].model.trim()}, ${os.cpus().length} logical cores, ` +
      `${Math.round(os.totalmem() / 2 ** 30)} GB`,
  );
  console.log(`bench flags: ${benchArgs.join(" ") || "(defaults)"}`);
  console.log("workers  ticks/s total  per worker  speedup  rss total MB  wall s");

  let base: number | null = null;
  for (const k of counts) {
    const t0 = performance.now();
    const results = await Promise.all(
      Array.from({ length: k }, (_, i) => runWorker(1000 + i, benchArgs)),
    );
    const wall = (performance.now() - t0) / 1000;
    const total = results.reduce((a, r) => a + r.ticksPerSec, 0);
    const rss = results.reduce((a, r) => a + r.rssMB, 0);
    base ??= total / k;
    console.log(
      `${String(k).padStart(7)}  ${String(Math.round(total)).padStart(13)}  ` +
        `${String(Math.round(total / k)).padStart(10)}  ` +
        `${(total / base).toFixed(1).padStart(7)}  ` +
        `${String(rss).padStart(12)}  ${wall.toFixed(0).padStart(6)}`,
    );
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
