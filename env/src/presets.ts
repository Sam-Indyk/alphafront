/**
 * The two FFA lobby shapes the live game runs, as GameConfigs.
 *
 * `publicFfa` copies `MapPlaylist.rollConfig("ffa")` in the pinned checkout.
 * `rankedFfa` copies the config of an archived ranked FFA record (game
 * d6aptmXxjH, played 7 Nov 2026): the ranked FFA lobby is created outside the
 * open-source server, so a record is the only place its settings appear.
 * Re-check both when the submodule is bumped.
 */
import {
  Difficulty,
  GameMapSize,
  GameMapType,
  GameMode,
  GameType,
  RankedType,
} from "@openfront/engine-api/game/GameTypes";
import { GameConfig } from "@openfront/engine-api/Schemas";

export function publicFfa(
  map: GameMapType,
  opts: { compact?: boolean; maxPlayers?: number } = {},
): GameConfig {
  const compact = opts.compact ?? false;
  return {
    donateGold: false,
    donateTroops: false,
    gameMap: map,
    maxPlayers: opts.maxPlayers,
    gameType: GameType.Public,
    gameMapSize: compact ? GameMapSize.Compact : GameMapSize.Normal,
    publicGameModifiers: { isCompact: compact || undefined },
    difficulty: Difficulty.Medium,
    infiniteGold: false,
    infiniteTroops: false,
    maxTimerValue: undefined,
    instantBuild: false,
    randomSpawn: false,
    nations: "default",
    gameMode: GameMode.FFA,
    bots: compact ? 100 : 400,
    spawnImmunityDuration: 5 * 10,
    disabledUnits: [],
    disableClanTags: true,
    overtime: { enabled: true },
  };
}

export function rankedFfa(
  map: GameMapType,
  opts: { maxPlayers?: number } = {},
): GameConfig {
  return {
    gameMap: map,
    difficulty: Difficulty.Medium,
    donateGold: false,
    donateTroops: false,
    gameType: GameType.Public,
    gameMode: GameMode.FFA,
    rankedType: RankedType.FreeForAll,
    gameMapSize: GameMapSize.Normal,
    nations: "disabled",
    bots: 400,
    infiniteGold: false,
    infiniteTroops: false,
    instantBuild: false,
    randomSpawn: false,
    maxPlayers: opts.maxPlayers ?? 5,
    maxTimerValue: 20,
    spawnImmunityDuration: 30 * 10,
    disabledUnits: [],
    disableClanTags: true,
  };
}

/** A valid gameID (10 letters and digits) for a numeric seed. */
export function gameIdFor(seed: number): string {
  return `AF${String(seed).padStart(8, "0")}`;
}
