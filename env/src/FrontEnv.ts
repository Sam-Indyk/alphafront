/**
 * A headless OpenFront game with caller-controlled seats.
 *
 * This is the engine exactly as a live client runs it: `createGameRunner` on
 * the wire-blanked start info, one `Turn` per tick, intents stamped with a
 * seat's clientID. Nothing in the engine is modified or bypassed, so a game
 * played here is a game the real client could have played, and its record
 * opens in OpenFront's own replay viewer.
 *
 * What determines a game, in full: the engine commit, `gameID` (every PRNG in
 * the simulation is seeded from it), `config`, the number of seats, and the
 * intents of every turn. `record()` carries all of them.
 */
import { TileRef } from "@openfront/engine-api/game/GameMap";
import {
  GameUpdateType,
  GameUpdateViewData,
  ErrorUpdate,
  HashUpdate,
  WinUpdate,
} from "@openfront/engine-api/game/GameUpdates";
import {
  GameConfig,
  Intent,
  StampedIntent,
  Turn,
  Winner,
} from "@openfront/engine-api/Schemas";
import { Game, Player } from "@openfront/engine/game/Game";
import {
  createGameRunner,
  createGameRunnerFromSnapshot,
  GameRunner,
} from "@openfront/engine/GameRunner";
import {
  createPartialGameRecord,
  toWireGameStartInfo,
} from "@openfront/shared/SharedUtil";
import {
  GameRecord,
  GameRecordSchema,
  PlayerRecord,
  WireGameStartInfo,
  WirePlayer,
} from "@openfront/shared/WireSchemas";
import { loadMapFiles } from "./maps";
import { Rng } from "./rng";

/** Arbitrary but fixed: the record's timestamps must not depend on the clock. */
const LOBBY_CREATED_AT = 1_700_000_000_000;

const GAME_ID = /^[A-Za-z0-9]{8,10}$/;

export interface EnvOptions {
  /** 8-10 letters or digits. Seeds every PRNG in the simulation. */
  gameID: string;
  config: GameConfig;
  /** Human-typed players the caller controls. */
  seats: number;
}

export interface SeatAction {
  seat: number;
  intent: Intent;
}

export interface Standing {
  seat: number;
  alive: boolean;
  /** Tick the seat lost its last tile, or null if it never died. */
  deathTick: number | null;
  tiles: number;
}

export function seatClientID(seat: number): string {
  return `AFseat${String(seat).padStart(3, "0")}`;
}

export class FrontEnv {
  readonly seatClientIDs: string[];
  /** State hash the engine emitted at each tick it hashes (every 10th). */
  readonly hashes = new Map<number, number>();

  private runner: GameRunner;
  private turns: Turn[] = [];
  private seatPlayers: (Player | null)[];
  private deathTicks: (number | null)[];
  private _winner: Winner | undefined;
  private _won = false;
  private error: string | undefined;
  /** False for a game restored from a snapshot: its early turns are not here. */
  private hasFullHistory = true;

  private constructor(
    readonly options: EnvOptions,
    private readonly wireStart: WireGameStartInfo,
    private readonly players: WirePlayer[],
  ) {
    this.seatClientIDs = players.map((p) => p.clientID);
    this.seatPlayers = players.map(() => null);
    this.deathTicks = players.map(() => null);
  }

  private static prepare(options: EnvOptions): FrontEnv {
    if (!GAME_ID.test(options.gameID)) {
      throw new Error(
        `gameID "${options.gameID}" must be 8-10 letters or digits`,
      );
    }
    const players: WirePlayer[] = [];
    for (let i = 0; i < options.seats; i++) {
      players.push({
        clientID: seatClientID(i),
        username: `Seat ${i}`,
        clanTag: null,
      });
    }
    const start: WireGameStartInfo = {
      gameID: options.gameID,
      lobbyCreatedAt: LOBBY_CREATED_AT,
      config: options.config,
      players,
    };
    // What every client simulates: the server blanks some player fields
    // (clan tags in FFA, names in anonymized lobbies) before sending them.
    return new FrontEnv(options, toWireGameStartInfo(start), players);
  }

  static async create(options: EnvOptions): Promise<FrontEnv> {
    const env = FrontEnv.prepare(options);
    env.runner = await createGameRunner(
      env.wireStart,
      undefined,
      loadMapFiles(options.config.gameMap, options.config.gameMapSize),
      (gu) => env.onUpdate(gu),
    );
    return env;
  }

  /**
   * Resumes a game from `snapshot()` bytes. `options` must be the ones the
   * snapshotted game was created with. The restored game continues with the
   * same results as the original, given the same intents.
   */
  static async restore(
    options: EnvOptions,
    snapshot: Uint8Array,
  ): Promise<FrontEnv> {
    const env = FrontEnv.prepare(options);
    env.hasFullHistory = false;
    env.runner = await createGameRunnerFromSnapshot(
      env.wireStart,
      snapshot,
      undefined,
      loadMapFiles(options.config.gameMap, options.config.gameMapSize),
      (gu) => env.onUpdate(gu),
    );
    return env;
  }

  private onUpdate(gu: GameUpdateViewData | ErrorUpdate): void {
    if ("errMsg" in gu) {
      this.error = `${gu.errMsg}\n${gu.stack ?? ""}`;
      return;
    }
    for (const hu of (gu.updates[GameUpdateType.Hash] ?? []) as HashUpdate[]) {
      this.hashes.set(hu.tick, hu.hash);
    }
    for (const wu of (gu.updates[GameUpdateType.Win] ?? []) as WinUpdate[]) {
      this._winner = wu.winner;
      this._won = true;
    }
  }

  get game(): Game {
    return this.runner.game;
  }

  get ticks(): number {
    return this.game.ticks();
  }

  /** True once the engine has declared a winner (or voided the game). */
  get done(): boolean {
    return this._won;
  }

  /** The engine's winner tuple; undefined while running or if voided. */
  get winner(): Winner | undefined {
    return this._winner;
  }

  /** The seat that won, or null: no winner yet, or a nation or tribe won. */
  get winnerSeat(): number | null {
    const w = this._winner;
    if (w === undefined || w[0] !== "player") return null;
    const seat = this.seatClientIDs.indexOf(w[1]);
    return seat === -1 ? null : seat;
  }

  seatPlayer(seat: number): Player | null {
    let p = this.seatPlayers[seat];
    if (p === null) {
      p = this.game.playerByClientID(this.seatClientIDs[seat]);
      this.seatPlayers[seat] = p;
    }
    return p;
  }

  /**
   * Runs `ticks` ticks. `actions` are sent on the first of them, as one turn,
   * the way the server bundles every intent it received in a 100 ms window.
   * An intent is initialised on the tick it arrives and first acts on the
   * next one. Stops early when the game ends. Returns the ticks run.
   */
  step(actions: readonly SeatAction[] = [], ticks = 1): number {
    let ran = 0;
    for (; ran < ticks && !this._won; ran++) {
      const turnNumber = this.game.ticks();
      const intents: StampedIntent[] =
        ran === 0
          ? actions.map((a) => ({
              ...a.intent,
              clientID: this.seatClientIDs[a.seat],
            }))
          : [];
      const turn: Turn = { turnNumber, intents };
      this.runner.addTurn(turn);
      const ok = this.runner.executeNextTick();
      if (!ok || this.error !== undefined) {
        throw new Error(
          `engine failed at turn ${turnNumber}: ${this.error ?? "tick refused"}`,
        );
      }
      const hash = this.hashes.get(turnNumber);
      this.turns.push(hash !== undefined ? { ...turn, hash } : turn);
      this.noteDeaths();
    }
    return ran;
  }

  private noteDeaths(): void {
    if (this.game.inSpawnPhase()) return;
    for (let seat = 0; seat < this.seatClientIDs.length; seat++) {
      if (this.deathTicks[seat] !== null) continue;
      const p = this.seatPlayer(seat);
      if (p !== null && p.hasSpawned() && !p.isAlive()) {
        this.deathTicks[seat] = this.game.ticks();
      }
    }
  }

  /**
   * Seats from best to worst: survivors by land held, then the dead by how
   * long they lasted. Agrees with the engine's winner whenever a seat won on
   * land, which is every FFA ending except a nation or tribe taking the map.
   */
  standings(): Standing[] {
    const rows: Standing[] = this.seatClientIDs.map((_, seat) => {
      const p = this.seatPlayer(seat);
      const alive = p !== null && p.isAlive();
      return {
        seat,
        alive,
        deathTick: this.deathTicks[seat],
        tiles: alive ? p!.numTilesOwned() : 0,
      };
    });
    const winner = this.winnerSeat;
    return rows.sort((a, b) => {
      if (a.seat === winner) return -1;
      if (b.seat === winner) return 1;
      if (a.alive !== b.alive) return a.alive ? -1 : 1;
      if (a.alive) return b.tiles - a.tiles;
      return (b.deathTick ?? 0) - (a.deathTick ?? 0);
    });
  }

  /**
   * Places every seat that has not spawned yet, retrying on tiles the engine
   * refuses (taken a tick earlier by a nation or tribe, or all water). Call
   * during the spawn phase. Deterministic for a given `rng` state.
   */
  spawnSeats(rng: Rng, maxRounds = 20): void {
    const minDist = this.game.config().minDistanceBetweenPlayers();
    for (let round = 0; round < maxRounds; round++) {
      if (!this.game.inSpawnPhase()) break;
      const pending: number[] = [];
      for (let seat = 0; seat < this.seatClientIDs.length; seat++) {
        const p = this.seatPlayer(seat);
        if (p === null || !p.hasSpawned()) pending.push(seat);
      }
      if (pending.length === 0) return;

      // Everyone already on the map, plus this round's picks.
      const taken: TileRef[] = [];
      for (const p of this.game.allPlayers()) {
        const t = p.spawnTile();
        if (t !== undefined) taken.push(t);
      }
      const actions: SeatAction[] = [];
      for (const seat of pending) {
        const tile = pickSpawnTile(this.game, rng, taken, minDist);
        if (tile === null) continue;
        taken.push(tile);
        actions.push({ seat, intent: { type: "spawn", tile } });
      }
      // A spawn intent is initialised on its tick and acts on the next.
      this.step(actions, 2);
    }
    const missing = this.seatClientIDs.filter((_, seat) => {
      const p = this.seatPlayer(seat);
      return p === null || !p.hasSpawned();
    });
    if (missing.length > 0) {
      throw new Error(`${missing.length} seats could not spawn`);
    }
  }

  /** Runs empty turns until the spawn phase ends. */
  finishSpawnPhase(): void {
    while (this.game.inSpawnPhase() && !this._won) {
      this.step([], 1);
    }
  }

  /** The whole simulation at this tick boundary. See `restore`. */
  snapshot(): Uint8Array {
    return this.runner.snapshot();
  }

  /**
   * The game as the server would archive it. Replays on the engine commit that
   * played it; pass that commit as `gitCommit`, or leave "DEV" for a dev
   * client, which accepts any record.
   */
  record(gitCommit = "DEV"): GameRecord {
    if (!this.hasFullHistory) {
      throw new Error("a restored game has no turns before its snapshot");
    }
    const playerRecords: PlayerRecord[] = this.players.map((p) => ({
      ...p,
      persistentID: null,
      stats: {},
    }));
    const partial = createPartialGameRecord(
      this.options.gameID,
      this.options.config,
      playerRecords,
      this.turns,
      LOBBY_CREATED_AT,
      LOBBY_CREATED_AT + this.turns.length * 100,
      this._winner,
      LOBBY_CREATED_AT,
    );
    return GameRecordSchema.parse(
      JSON.parse(JSON.stringify({ ...partial, gitCommit })),
    );
  }

  /** Every turn played so far, in order. */
  playedTurns(): readonly Turn[] {
    return this.turns;
  }
}

/**
 * A free land tile at least `minDist` (Manhattan) from every tile in `taken`,
 * or null if none turns up. The spacing is the engine's own for random spawns.
 */
export function pickSpawnTile(
  game: Game,
  rng: Rng,
  taken: readonly TileRef[],
  minDist: number,
  tries = 4000,
): TileRef | null {
  const map = game.map();
  const size = map.width() * map.height();
  for (let i = 0; i < tries; i++) {
    const tile = rng.int(size);
    if (!map.isLand(tile) || map.hasOwner(tile) || map.isImpassable(tile)) {
      continue;
    }
    if (map.isBorder(tile)) continue;
    // Relax the spacing as tries run out, as the engine's spawner does.
    const need = i < tries / 2 ? minDist : 0;
    let ok = true;
    for (const other of taken) {
      if (map.manhattanDist(other, tile) < need) {
        ok = false;
        break;
      }
    }
    if (ok) return tile;
  }
  return null;
}
