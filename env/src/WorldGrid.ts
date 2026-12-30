/**
 * The map summarised on a coarse grid, once per decision, for every seat.
 *
 * The network cannot point at one of two million tiles, so it points at a
 * cell. This records, for each cell, who holds land in it and one concrete
 * tile per use (somewhere to build, somewhere to land a boat, ...). A cell is
 * offered to the policy only if such a tile exists, and decoding an action
 * returns that same tile, so a mask and what it decodes to cannot disagree.
 *
 * Tiles are sampled every `STRIDE` in each direction. A cell whose only valid
 * tile falls between samples is therefore not offered. That loses a little
 * placement freedom and never offers an illegal cell.
 */
import { TileRef } from "@openfront/engine-api/game/GameMap";
import { Structures } from "@openfront/engine-api/game/GameTypes";
import { Game } from "@openfront/engine/game/Game";

export const CELL = 16;
const STRIDE = 2;

/** One owner's land in one cell. Tiles are -1 when there is none. */
export interface Holding {
  /** The owner's smallID; 0 is unclaimed land. */
  owner: number;
  /** Sampled tiles held, out of (CELL / STRIDE)^2. */
  count: number;
  /** Any tile held. */
  any: TileRef;
  /** A tile far enough from every structure to build on. */
  open: TileRef;
  /** The same, on the shore: what a port needs. */
  openShore: TileRef;
  /** A shore tile: where a boat can land. */
  shore: TileRef;
}

export class WorldGrid {
  readonly cols: number;
  readonly rows: number;
  readonly cells: number;
  readonly tick: number;
  /** Per cell, the owners with land in it, largest first. */
  readonly holdings: Holding[][];
  /** Per cell, a sampled water tile or -1. */
  readonly water: Int32Array;
  /** Sampled water tiles per cell. */
  readonly waterCount: Uint16Array;
  /** Sampled tiles with fallout, and sampled tiles on a frontier, per cell. */
  readonly fallout: Uint16Array;
  readonly edges: Uint16Array;
  /**
   * Sampled border length between two owners, lower smallID first, keyed
   * `low * 65536 + high`. 0 is unclaimed land.
   */
  readonly borders = new Map<number, number>();
  readonly samplesPerCell = (CELL / STRIDE) ** 2;
  /** Cells where each owner holds land, by smallID. */
  readonly cellsOf = new Map<number, number[]>();

  constructor(readonly game: Game) {
    const map = game.map();
    const w = map.width();
    const h = map.height();
    this.tick = game.ticks();
    this.cols = Math.ceil(w / CELL);
    this.rows = Math.ceil(h / CELL);
    this.cells = this.cols * this.rows;
    this.water = new Int32Array(this.cells).fill(-1);
    this.waterCount = new Uint16Array(this.cells);
    this.fallout = new Uint16Array(this.cells);
    this.edges = new Uint16Array(this.cells);
    this.holdings = new Array<Holding[]>(this.cells);

    const blocked = this.nearStructures(w, h);
    const sw = Math.ceil(w / STRIDE);
    for (let cell = 0; cell < this.cells; cell++) {
      const x0 = (cell % this.cols) * CELL;
      const y0 = Math.floor(cell / this.cols) * CELL;
      const list: Holding[] = [];
      for (let y = y0; y < Math.min(y0 + CELL, h); y += STRIDE) {
        for (let x = x0; x < Math.min(x0 + CELL, w); x += STRIDE) {
          const t = y * w + x;
          if (!map.isLand(t)) {
            if (this.water[cell] === -1) this.water[cell] = t;
            this.waterCount[cell]++;
            continue;
          }
          if (map.isImpassable(t)) continue;
          const owner = map.ownerID(t);
          if (map.hasFallout(t)) this.fallout[cell]++;
          if (x + 1 < w) this.noteBorder(cell, owner, t + 1);
          if (y + 1 < h) this.noteBorder(cell, owner, t + w);
          let e = list.find((o) => o.owner === owner);
          if (e === undefined) {
            e = { owner, count: 0, any: t, open: -1, openShore: -1, shore: -1 };
            list.push(e);
          }
          e.count++;
          const free = blocked[(y / STRIDE) * sw + x / STRIDE] === 0;
          if (free && e.open === -1) e.open = t;
          if ((e.shore === -1 || (free && e.openShore === -1)) && map.isShore(t)) {
            if (e.shore === -1) e.shore = t;
            if (free) e.openShore = t;
          }
        }
      }
      // Ties go to the lower ID, so the order never depends on scan order.
      list.sort((a, b) => b.count - a.count || a.owner - b.owner);
      this.holdings[cell] = list;
      for (const e of list) {
        const cells = this.cellsOf.get(e.owner);
        if (cells === undefined) this.cellsOf.set(e.owner, [cell]);
        else cells.push(cell);
      }
    }
  }

  private noteBorder(cell: number, owner: number, next: TileRef): void {
    const map = this.game.map();
    const other = map.ownerID(next);
    if (other === owner || !map.isLand(next) || map.isImpassable(next)) return;
    const key = Math.min(owner, other) * 65536 + Math.max(owner, other);
    this.borders.set(key, (this.borders.get(key) ?? 0) + 1);
    this.edges[cell]++;
  }

  /** Marks sampled tiles too close to any structure, of any owner, to build. */
  private nearStructures(w: number, h: number): Uint8Array {
    const sw = Math.ceil(w / STRIDE);
    const blocked = new Uint8Array(sw * Math.ceil(h / STRIDE));
    const minDist = this.game.config().structureMinDist();
    const up = (v: number) => Math.ceil(Math.max(0, v) / STRIDE) * STRIDE;
    for (const unit of this.game.units(Structures.types)) {
      const ux = unit.tile() % w;
      const uy = Math.floor(unit.tile() / w);
      for (let y = up(uy - minDist); y <= Math.min(h - 1, uy + minDist); y += STRIDE) {
        for (let x = up(ux - minDist); x <= Math.min(w - 1, ux + minDist); x += STRIDE) {
          if ((x - ux) ** 2 + (y - uy) ** 2 < minDist * minDist) {
            blocked[(y / STRIDE) * sw + x / STRIDE] = 1;
          }
        }
      }
    }
    return blocked;
  }

  cellOf(tile: TileRef): number {
    const w = this.game.width();
    const x = Math.floor((tile % w) / CELL);
    return Math.floor(Math.floor(tile / w) / CELL) * this.cols + x;
  }

  holding(cell: number, owner: number): Holding | undefined {
    return this.holdings[cell].find((e) => e.owner === owner);
  }
}
