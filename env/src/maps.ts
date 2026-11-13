import {
  GameMapSize,
  GameMapType,
} from "@openfront/engine-api/game/GameTypes";
import { MapFiles, MapManifest } from "@openfront/engine-api/game/MapFiles";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

/** The pinned OpenFront checkout this package runs against. */
export const OPENFRONT_ROOT = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../openfront",
);

const MAPS_DIR = path.join(OPENFRONT_ROOT, "resources/maps");

/** Accepts the enum key ("World", "indiansubcontinent") or the display name. */
export function resolveMap(name: string): GameMapType {
  const wanted = name.toLowerCase().replace(/[\s_-]/g, "");
  for (const [key, value] of Object.entries(GameMapType)) {
    if (
      key.toLowerCase() === wanted ||
      value.toLowerCase().replace(/[\s_-]/g, "") === wanted
    ) {
      return value as GameMapType;
    }
  }
  throw new Error(`unknown map "${name}"`);
}

function mapDir(map: GameMapType): string {
  const key = Object.keys(GameMapType).find(
    (k) => GameMapType[k as keyof typeof GameMapType] === map,
  );
  if (key === undefined) throw new Error(`unknown map: ${map}`);
  return path.join(MAPS_DIR, key.toLowerCase());
}

// Raw file bytes, read once per process. A game mutates its terrain (water
// nukes turn land into sea), so every game gets its own copy.
const binCache = new Map<string, Buffer>();
const manifestCache = new Map<string, string>();

function bin(dir: string, name: string): Uint8Array {
  const file = path.join(dir, name);
  let cached = binCache.get(file);
  if (cached === undefined) {
    cached = fs.readFileSync(file);
    binCache.set(file, cached);
  }
  return new Uint8Array(cached); // copies
}

function manifest(dir: string): MapManifest {
  let text = manifestCache.get(dir);
  if (text === undefined) {
    text = fs.readFileSync(path.join(dir, "manifest.json"), "utf8");
    manifestCache.set(dir, text);
  }
  return JSON.parse(text) as MapManifest;
}

/**
 * The files a game on this map and size reads, with fresh buffers. Same
 * selection as `loadMapFiles` in @openfront/shared: a normal game reads the
 * full map and its 4x miniature, a compact game the 4x and 16x.
 */
export function loadMapFiles(
  map: GameMapType,
  mapSize: GameMapSize,
): MapFiles {
  const dir = mapDir(map);
  if (mapSize === GameMapSize.Normal) {
    return {
      map,
      mapSize,
      manifest: manifest(dir),
      mapBin: bin(dir, "map.bin"),
      map4xBin: bin(dir, "map4x.bin"),
    };
  }
  return {
    map,
    mapSize,
    manifest: manifest(dir),
    map4xBin: bin(dir, "map4x.bin"),
    map16xBin: bin(dir, "map16x.bin"),
  };
}
