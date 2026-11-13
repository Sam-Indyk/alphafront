/**
 * A simple scripted seat: expand into free land, hit the weakest neighbour
 * when troops are high, build cities, and make, answer and occasionally break
 * alliances. It exists to exercise the environment and as the lowest rung of
 * the baseline ladder. It is not meant to be good.
 *
 * Deterministic given the game state and its own `Rng`.
 */
import { PlayerType, UnitType } from "@openfront/engine-api/game/GameTypes";
import { Intent } from "@openfront/engine-api/Schemas";
import { Player } from "@openfront/engine/game/Game";
import { FrontEnv } from "./FrontEnv";
import { Rng } from "./rng";

export interface ExpanderParams {
  /** Troops as a share of the cap above which it expands into free land. */
  expandAt: number;
  /** ...and above which it attacks another player. */
  attackAt: number;
  /** Share of current troops sent per attack. */
  expandShare: number;
  attackShare: number;
  /** Chance per decision of offering an alliance to a neighbour. */
  offerAlliance: number;
  /** Chance of accepting an incoming request (otherwise it is rejected). */
  acceptAlliance: number;
  /** Chance per decision of breaking one alliance it holds. */
  betray: number;
}

export const DEFAULT_EXPANDER: ExpanderParams = {
  expandAt: 0.4,
  attackAt: 0.55,
  expandShare: 0.2,
  attackShare: 0.3,
  offerAlliance: 0.02,
  acceptAlliance: 0.5,
  betray: 0.003,
};

export function expanderPolicy(
  env: FrontEnv,
  seat: number,
  rng: Rng,
  params: ExpanderParams = DEFAULT_EXPANDER,
): Intent[] {
  const game = env.game;
  const me = env.seatPlayer(seat);
  if (me === null || !me.isAlive() || game.inSpawnPhase()) return [];

  const out: Intent[] = [];

  // Answer every pending request. Sending a request back is how the game
  // accepts one; there is no separate accept intent.
  for (const req of me.incomingAllianceRequests()) {
    const from = req.requestor().id();
    if (rng.chance(params.acceptAlliance)) {
      out.push({ type: "allianceRequest", recipient: from });
    } else {
      out.push({ type: "allianceReject", requestor: from });
    }
  }

  const near = me.nearby();
  const rivals = near.filter((n): n is Player => n.isPlayer());

  const allies = me.allies();
  if (allies.length > 0 && rng.chance(params.betray)) {
    out.push({ type: "breakAlliance", recipient: rng.pick(allies).id() });
  }
  if (rng.chance(params.offerAlliance)) {
    const candidates = rivals.filter(
      (r) => r.type() !== PlayerType.Bot && me.canSendAllianceRequest(r),
    );
    if (candidates.length > 0) {
      out.push({ type: "allianceRequest", recipient: rng.pick(candidates).id() });
    }
  }

  const troops = me.troops();
  const fill = troops / game.config().maxTroops(me);
  if (near.some((n) => !n.isPlayer())) {
    if (fill > params.expandAt) {
      out.push({
        type: "attack",
        targetID: game.terraNullius().id(),
        troops: troops * params.expandShare,
      });
    }
  } else if (fill > params.attackAt) {
    let weakest: Player | null = null;
    for (const r of rivals) {
      if (!me.canAttackPlayer(r)) continue;
      if (weakest === null || r.troops() < weakest.troops()) weakest = r;
    }
    if (weakest !== null) {
      out.push({
        type: "attack",
        targetID: weakest.id(),
        troops: troops * params.attackShare,
      });
    }
  }

  const cityCost = game.unitInfo(UnitType.City).cost(game, me);
  if (me.gold() >= cityCost) {
    const tile = pickBuildTile(me, UnitType.City, rng);
    if (tile !== null) {
      out.push({ type: "build_unit", unit: UnitType.City, tile });
    }
  }

  return out;
}

/** A tile the engine will accept for this building, or null. */
function pickBuildTile(me: Player, unit: UnitType, rng: Rng): number | null {
  const spawn = me.spawnTile();
  if (spawn !== undefined && me.canBuild(unit, spawn) !== false) return spawn;
  // Reservoir-sample a few border tiles: cheap next to scanning all territory.
  const sample: number[] = [];
  let seen = 0;
  for (const tile of me.borderTiles()) {
    seen++;
    if (sample.length < 6) sample.push(tile);
    else if (rng.int(seen) < 6) sample[rng.int(6)] = tile;
  }
  for (const tile of sample) {
    if (me.canBuild(unit, tile) !== false) return tile;
  }
  return null;
}
