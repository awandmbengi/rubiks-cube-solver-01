// Rubik's Cube solver — a genuine Kociemba two-phase solver, written from scratch.
//
// Reads every /input/<id>/cube.txt (54-letter Kociemba facelet string, faces U R F D L B)
// and writes /output/<id>/solution.txt with a short move string in the half-turn metric.
//
// Method: phase 1 orients all corners/edges and puts the UD-slice edges into the slice;
// phase 2 permutes within the phase-2 subgroup (U/D quarter turns, R/L/F/B half turns).
// Both phases run iterative-deepening DFS with admissible pruning tables that are built
// at run time by breadth-first search, so the repository ships no lookup data at all.
// The search budget is counted in nodes, never in wall-clock time, so two runs on the
// same set always produce byte-identical output.
//
// v4 refinements over v3: a third phase-1 pruning table (twist, flip) joins
// the (slice, twist) and (slice, flip) tables, cutting the phase-1 tree by
// ~55% and the wall time nearly in half; the freed budget funds one targeted
// phase-1 depth-13 scan per hard cube (best forward axis only, shared node
// budget), which is the only place a shorter solution can still hide now
// that every depth-12 tree is scanned exhaustively.
//
// v3 refinements over v2: phase 1 now collects only solutions at the current depth
// whose phase-2 lower bound can still beat the best, so the solution cap is spent
// on promising states and the tree is scanned instead of stopping at the first
// 12000; phase 2 searches by iterative deepening, so it returns the shortest
// phase-2 path instead of the first one the DFS happens to reach; a phase-1
// budget abort still tries the partial collection it leaves behind; and a cube
// stops being worked on once it reaches 17 moves, saving the wall time for
// cubes that still need it.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------------------
// Cube geometry: the 54 facelets, Kociemba order, faces U, R, F, D, L, B.
// A facelet index is 9 * face + position (0..8), read row by row as the face is
// seen from outside, U up for the side faces.
// ---------------------------------------------------------------------------
const FACES = 'URFDLB';
const f = (face: string, n: number): number => 9 * FACES.indexOf(face) + n - 1;

// Corners, in the order URF, UFL, ULB, UBR, DFR, DLF, DBL, DRB. Each entry lists
// the three facelets of that corner position, in the order of its colour name.
const CORNER_FACELET: number[][] = [
  [f('U', 9), f('R', 1), f('F', 3)], [f('U', 7), f('F', 1), f('L', 3)],
  [f('U', 1), f('L', 1), f('B', 3)], [f('U', 3), f('B', 1), f('R', 3)],
  [f('D', 3), f('F', 9), f('R', 7)], [f('D', 1), f('L', 9), f('F', 7)],
  [f('D', 7), f('B', 9), f('L', 7)], [f('D', 9), f('R', 9), f('B', 7)],
];
// Edges, in the order UR, UF, UL, UB, DR, DF, DL, DB, FR, FL, BL, BR.
const EDGE_FACELET: number[][] = [
  [f('U', 6), f('R', 2)], [f('U', 8), f('F', 2)], [f('U', 4), f('L', 2)], [f('U', 2), f('B', 2)],
  [f('D', 6), f('R', 8)], [f('D', 2), f('F', 8)], [f('D', 4), f('L', 8)], [f('D', 8), f('B', 8)],
  [f('F', 6), f('R', 4)], [f('F', 4), f('L', 6)], [f('B', 6), f('L', 4)], [f('B', 4), f('R', 6)],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

// The six face turns as cubie permutations. cp[i] is the corner that moves into
// position i, co[i] the twist added there; ep/eo the same for edges. A clockwise
// quarter turn of the face, as seen looking straight at it.
const BASIC: { cp: number[]; co: number[]; ep: number[]; eo: number[] }[] = [
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] },
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] },
];

// Move numbering: m = face * 3 + power, power 0 = quarter turn, 1 = half turn,
// 2 = counter-quarter turn. Applying move m means applying BASIC[face] power+1 times.
const moveName = (m: number): string => FACES[(m / 3) | 0] + ['', '2', "'"][m % 3];
const invMove = (m: number): number => (m % 3 === 1 ? m : (m / 3 | 0) * 3 + (m % 3 === 0 ? 2 : 0));

// ---------------------------------------------------------------------------
// Whole-cube rotations, for solving the same cube under a different phase-1
// axis. A rotation is a permutation of the 54 facelet indices: the sticker
// at old index i moves to new index perm[i]. The x-rotation sends U->F,
// F->D, D->B, B->U (so the solver's UD axis is the old FB axis); the
// z-rotation sends U->L, L->D, D->R, R->U (UD axis is the old RL axis).
// The grid map per old face comes from 3-D coordinates: a facelet is a
// (cubie position, face normal) pair, and the rotation sends both through
// (x,y,z) -> (x,-z,y) for x, (-y,x,z) for z. A move on the rotated cube's
// face F' is the same turn of the original cube's face that the rotation
// carried there (moveFace: new face -> old face), with the same power,
// because a proper rotation preserves clockwise-ness. Relabelling the
// letters of a rotated facelet string by the rotation's face cycle puts
// the centres back on their own faces, so the string names the rotated
// cube in the solver's standard orientation (and parses). Verified:
// rotate+relabel turns (solved + b) into (solved + R(b)) for every basic
// face turn b, and every practice cube parses under all three rotations.
// ---------------------------------------------------------------------------
function rotPerm(
  faceMap: [string, string][],
  gridMap: (face: string, r: number, c: number) => [number, number],
): number[] {
  const perm = new Array<number>(54);
  for (const [oldF, newF] of faceMap) {
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        const [nr, nc] = gridMap(oldF, r, c);
        perm[9 * FACES.indexOf(oldF) + 3 * r + c] = 9 * FACES.indexOf(newF) + 3 * nr + nc;
      }
    }
  }
  return perm;
}

// Under the x-rotation U and F keep their grid; D and B flip 180 degrees;
// R and L turn 90 degrees in opposite senses.
const X_GRID = (face: string, r: number, c: number): [number, number] =>
  face === 'R' ? [2 - c, r]
  : face === 'L' ? [c, 2 - r]
  : face === 'D' || face === 'B' ? [2 - r, 2 - c]
  : [r, c];
// Under the z-rotation every face turns 90 degrees, except B which turns
// the other way (it is seen from the opposite side of the axis).
const Z_GRID = (face: string, r: number, c: number): [number, number] =>
  face === 'B' ? [c, 2 - r] : [2 - c, r];

const ROTATIONS: { name: string; perm: number[]; moveFace: number[] }[] = [
  {
    name: 'UD',
    perm: rotPerm(
      [['U', 'U'], ['R', 'R'], ['F', 'F'], ['D', 'D'], ['L', 'L'], ['B', 'B']],
      (_f, r, c) => [r, c] as [number, number],
    ),
    moveFace: [0, 1, 2, 3, 4, 5],
  },
  {
    name: 'FB',
    perm: rotPerm(
      [['U', 'F'], ['F', 'D'], ['D', 'B'], ['B', 'U'], ['R', 'R'], ['L', 'L']],
      X_GRID,
    ),
    // New face -> old face: U<-B, R<-R, F<-U, D<-F, L<-L, B<-D.
    moveFace: [5, 1, 0, 2, 4, 3],
  },
  {
    name: 'RL',
    perm: rotPerm(
      [['U', 'L'], ['L', 'D'], ['D', 'R'], ['R', 'U'], ['F', 'F'], ['B', 'B']],
      Z_GRID,
    ),
    // New face -> old face: U<-R, R<-D, F<-F, D<-L, L<-U, B<-B.
    moveFace: [1, 3, 2, 4, 0, 5],
  },
];

function rotateFacelets(s: string, perm: number[]): string {
  const out = new Array<string>(54);
  for (let i = 0; i < 54; i++) out[perm[i]] = s[i];
  return out.join('');
}

// Map a move number from rotated-cube faces back to original-cube faces.
function unmapMove(m: number, moveFace: number[]): number {
  return moveFace[(m / 3) | 0] * 3 + (m % 3);
}

const RELABEL: Record<string, Record<string, string>> = {
  UD: { U: 'U', R: 'R', F: 'F', D: 'D', L: 'L', B: 'B' },
  FB: { U: 'F', F: 'D', D: 'B', B: 'U', R: 'R', L: 'L' },
  RL: { U: 'L', L: 'D', D: 'R', R: 'U', F: 'F', B: 'B' },
};

function rotRelabel(s: string, rotName: string, perm: number[]): string {
  const r = rotateFacelets(s, perm);
  const m = RELABEL[rotName];
  return [...r].map((ch) => m[ch]).join('');
}

// ---------------------------------------------------------------------------
// Cube in cubie form: cp/co (8 corners), ep/eo (12 edges). cp[i] is the cubie
// sitting at position i; co[i] its twist (0..2), eo[i] its flip (0..1).
// ---------------------------------------------------------------------------
class Cube {
  cp: number[];
  co: number[];
  ep: number[];
  eo: number[];

  constructor(cp?: number[], co?: number[], ep?: number[], eo?: number[]) {
    this.cp = cp ?? [0, 1, 2, 3, 4, 5, 6, 7];
    this.co = co ?? [0, 0, 0, 0, 0, 0, 0, 0];
    this.ep = ep ?? [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    this.eo = eo ?? [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
  }

  clone(): Cube {
    return new Cube(this.cp.slice(), this.co.slice(), this.ep.slice(), this.eo.slice());
  }

  // Compose this cube with a face turn b (this := this * b): the cubie that b
  // moves into position i comes from the position b names, carrying its twist.
  private multiplyCorners(b: { cp: number[]; co: number[] }): void {
    const cp = new Array<number>(8);
    const co = new Array<number>(8);
    for (let i = 0; i < 8; i++) {
      cp[i] = this.cp[b.cp[i]];
      co[i] = (this.co[b.cp[i]] + b.co[i]) % 3;
    }
    this.cp = cp;
    this.co = co;
  }

  private multiplyEdges(b: { ep: number[]; eo: number[] }): void {
    const ep = new Array<number>(12);
    const eo = new Array<number>(12);
    for (let i = 0; i < 12; i++) {
      ep[i] = this.ep[b.ep[i]];
      eo[i] = (this.eo[b.ep[i]] + b.eo[i]) % 2;
    }
    this.ep = ep;
    this.eo = eo;
  }

  // Apply move number m (face * 3 + power).
  turn(m: number): Cube {
    const b = BASIC[(m / 3) | 0];
    const times = (m % 3) + 1;
    for (let k = 0; k < times; k++) {
      this.multiplyCorners(b);
      this.multiplyEdges(b);
    }
    return this;
  }

  apply(moves: number[]): Cube {
    for (const m of moves) this.turn(m);
    return this;
  }

  isSolved(): boolean {
    for (let i = 0; i < 8; i++) if (this.cp[i] !== i || this.co[i] !== 0) return false;
    for (let i = 0; i < 12; i++) if (this.ep[i] !== i || this.eo[i] !== 0) return false;
    return true;
  }

  // The inverse cube: undoing this cube. The cubie at position i (cp[i], co[i])
  // goes back to position cp[i] with the opposite twist.
  inverse(): Cube {
    const cp = new Array<number>(8);
    const co = new Array<number>(8);
    for (let i = 0; i < 8; i++) {
      cp[this.cp[i]] = i;
      co[this.cp[i]] = (3 - this.co[i]) % 3;
    }
    const ep = new Array<number>(12);
    const eo = new Array<number>(12);
    for (let i = 0; i < 12; i++) {
      ep[this.ep[i]] = i;
      eo[this.ep[i]] = this.eo[i];
    }
    return new Cube(cp, co, ep, eo);
  }

  // The facelet string of this cube.
  toFacelets(): string {
    const out = new Array<string>(54);
    for (let i = 0; i < 6; i++) out[9 * i + 4] = FACES[i];
    for (let i = 0; i < 8; i++) {
      for (let n = 0; n < 3; n++) {
        out[CORNER_FACELET[i][(n + this.co[i]) % 3]] = CORNER_COLOR[this.cp[i]][n];
      }
    }
    for (let i = 0; i < 12; i++) {
      for (let n = 0; n < 2; n++) {
        out[EDGE_FACELET[i][(n + this.eo[i]) % 2]] = EDGE_COLOR[this.ep[i]][n];
      }
    }
    return out.join('');
  }

  // Parse a 54-letter facelet string into a cube, or null when it names no cube.
  static fromFacelets(s: string): Cube | null {
    if (!/^[URFDLB]{54}$/.test(s)) return null;
    for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACES[i]) return null;
    const c = new Cube();
    const seenC = new Set<number>();
    for (let i = 0; i < 8; i++) {
      let ori = 0;
      while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
      if (ori === 3) return null;
      const col1 = s[CORNER_FACELET[i][(ori + 1) % 3]];
      const col2 = s[CORNER_FACELET[i][(ori + 2) % 3]];
      const j = CORNER_COLOR.findIndex(
        (cc) => cc[0] === s[CORNER_FACELET[i][ori]] && cc[1] === col1 && cc[2] === col2,
      );
      if (j < 0 || seenC.has(j)) return null;
      seenC.add(j);
      c.cp[i] = j;
      c.co[i] = ori;
    }
    const seenE = new Set<number>();
    for (let i = 0; i < 12; i++) {
      const a = s[EDGE_FACELET[i][0]];
      const b = s[EDGE_FACELET[i][1]];
      let j = EDGE_COLOR.findIndex((ec) => ec[0] === a && ec[1] === b);
      let o = 0;
      if (j < 0) {
        j = EDGE_COLOR.findIndex((ec) => ec[0] === b && ec[1] === a);
        o = 1;
      }
      if (j < 0 || seenE.has(j)) return null;
      seenE.add(j);
      c.ep[i] = j;
      c.eo[i] = o;
    }
    if (c.toFacelets() !== s) return null;
    return c;
  }
}

// ---------------------------------------------------------------------------
// Coordinates. Each is a small integer that captures one aspect of the cube;
// a move table maps (coordinate, move) to the coordinate after that move.
// All move tables are computed at run time from representative cubes, so the
// repository ships no tables.
// ---------------------------------------------------------------------------
const POW3 = [1, 3, 9, 27, 81, 243, 729];
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];

function binom(n: number, k: number): number {
  if (k < 0 || k > n || n < 0) return 0;
  let r = 1;
  for (let i = 0; i < k; i++) r = (r * (n - i)) / (i + 1);
  return r;
}

// Corner twist: base-3 number of the first seven corners' twists (the eighth
// is fixed by the twist sum being 0 mod 3). Range 0..2186.
function twistIdx(c: Cube): number {
  let t = 0;
  for (let i = 0; i < 7; i++) t += c.co[i] * POW3[i];
  return t;
}

// Edge flip: bits of the first eleven edges' flips. Range 0..2047.
function flipIdx(c: Cube): number {
  let t = 0;
  for (let i = 0; i < 11; i++) t += c.eo[i] << i;
  return t;
}

// UD-slice: the combination rank of the eight non-slice edges' positions among
// the twelve edge slots, colex order. The solved cube has them in slots 0..7,
// so its index is 0. Range 0..494.
function sliceIdx(c: Cube): number {
  const pos: number[] = [];
  for (let i = 0; i < 12; i++) if (c.ep[i] < 8) pos.push(i);
  let idx = 0;
  for (let i = 0; i < 8; i++) idx += binom(pos[i], i + 1);
  return idx;
}

// Factorial rank of a permutation of 0..n-1. Range 0..n!-1.
function permRank(p: number[]): number {
  let r = 0;
  for (let i = 0; i < p.length; i++) {
    let smaller = 0;
    for (let j = i + 1; j < p.length; j++) if (p[j] < p[i]) smaller++;
    r += smaller * FACT[p.length - 1 - i];
  }
  return r;
}

// Corner permutation rank. Range 0..40319.
function cpIdx(c: Cube): number {
  return permRank(c.cp);
}

// Permutation rank of the eight non-slice edges in slots 0..7 (phase 2 only).
function ep8Idx(c: Cube): number {
  return permRank(c.ep.slice(0, 8));
}

// Permutation rank of the four slice edges in slots 8..11 (phase 2 only).
function slicePermIdx(c: Cube): number {
  return permRank(c.ep.slice(8, 12).map((v) => v - 8));
}

// --- Unranking: build a representative cube with a given coordinate value. ---

function cubeWithTwist(t: number): Cube {
  const co = new Array<number>(8).fill(0);
  let sum = 0;
  for (let i = 0; i < 7; i++) {
    co[i] = Math.floor(t / POW3[i]) % 3;
    sum += co[i];
  }
  co[7] = (3 - (sum % 3)) % 3;
  return new Cube(undefined, co);
}

function cubeWithFlip(f: number): Cube {
  const eo = new Array<number>(12).fill(0);
  let sum = 0;
  for (let i = 0; i < 11; i++) {
    eo[i] = (f >> i) & 1;
    sum += eo[i];
  }
  eo[11] = sum % 2;
  return new Cube(undefined, undefined, undefined, eo);
}

function cubeWithSlice(s: number): Cube {
  // Colex unranking: pick the largest p with C(p, k) <= s, for k = 8..1.
  // The eight positions hold the non-slice edges 0..7, in order.
  const pos: number[] = [];
  let rest = s;
  for (let k = 8; k >= 1; k--) {
    let p = k - 1;
    while (binom(p + 1, k) <= rest) p++;
    pos.push(p);
    rest -= binom(p, k);
  }
  pos.sort((a, b) => a - b);
  const ep = new Array<number>(12).fill(-1);
  for (let i = 0; i < 8; i++) ep[pos[i]] = i;
  let next = 8;
  for (let i = 0; i < 12; i++) {
    if (ep[i] < 0) ep[i] = next++;
  }
  return new Cube(undefined, undefined, ep);
}

function permUnrank(idx: number, n: number): number[] {
  const avail: number[] = [];
  for (let i = 0; i < n; i++) avail.push(i);
  const out: number[] = [];
  let rest = idx;
  for (let i = n; i >= 1; i--) {
    const f = FACT[i - 1];
    const q = Math.floor(rest / f);
    rest %= f;
    out.push(avail.splice(q, 1)[0]);
  }
  return out;
}

function cubeWithCp(idx: number): Cube {
  return new Cube(permUnrank(idx, 8));
}

function cubeWithEp8(idx: number): Cube {
  const ep = permUnrank(idx, 8).concat([8, 9, 10, 11]);
  return new Cube(undefined, undefined, ep);
}

function cubeWithSlicePerm(idx: number): Cube {
  const ep = [0, 1, 2, 3, 4, 5, 6, 7].concat(permUnrank(idx, 4).map((v) => v + 8));
  return new Cube(undefined, undefined, ep);
}

// Phase-2 moves: quarter turns of U and D, half turns of R, L, F, B.
const P2_MOVES = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16];

// Move tables, filled once at start-up.
let TWIST_MOVE: Uint16Array;
let FLIP_MOVE: Uint16Array;
let SLICE_MOVE: Uint16Array;
let CP_MOVE: Uint16Array;
let EP8_MOVE: Uint16Array;
let SLICEPERM_MOVE: Uint8Array;

function buildMoveTables(): void {
  TWIST_MOVE = new Uint16Array(2187 * 18);
  for (let t = 0; t < 2187; t++) {
    for (let m = 0; m < 18; m++) {
      TWIST_MOVE[t * 18 + m] = twistIdx(cubeWithTwist(t).turn(m));
    }
  }
  FLIP_MOVE = new Uint16Array(2048 * 18);
  for (let f = 0; f < 2048; f++) {
    for (let m = 0; m < 18; m++) {
      FLIP_MOVE[f * 18 + m] = flipIdx(cubeWithFlip(f).turn(m));
    }
  }
  SLICE_MOVE = new Uint16Array(495 * 18);
  for (let s = 0; s < 495; s++) {
    for (let m = 0; m < 18; m++) {
      SLICE_MOVE[s * 18 + m] = sliceIdx(cubeWithSlice(s).turn(m));
    }
  }
  CP_MOVE = new Uint16Array(40320 * 10);
  for (let p = 0; p < 40320; p++) {
    for (let k = 0; k < 10; k++) {
      CP_MOVE[p * 10 + k] = cpIdx(cubeWithCp(p).turn(P2_MOVES[k]));
    }
  }
  EP8_MOVE = new Uint16Array(40320 * 10);
  for (let p = 0; p < 40320; p++) {
    for (let k = 0; k < 10; k++) {
      EP8_MOVE[p * 10 + k] = ep8Idx(cubeWithEp8(p).turn(P2_MOVES[k]));
    }
  }
  SLICEPERM_MOVE = new Uint8Array(24 * 10);
  for (let p = 0; p < 24; p++) {
    for (let k = 0; k < 10; k++) {
      SLICEPERM_MOVE[p * 10 + k] = slicePermIdx(cubeWithSlicePerm(p).turn(P2_MOVES[k]));
    }
  }
}

// ---------------------------------------------------------------------------
// Pruning tables: breadth-first distances, built at run time. A table entry is
// a lower bound on the moves still needed from that (partial) state, so the
// depth-first search can cut any branch that cannot reach the goal in time.
// ---------------------------------------------------------------------------
let P1_TWIST: Uint8Array; // [slice * 2187 + twist]
let P1_FLIP: Uint8Array; // [slice * 2048 + flip]
let P1_TF: Uint8Array; // [twist * 2048 + flip]: the exact phase-1 distance of the
// (twist, flip) projection, ignoring the slice. It is the third pairwise
// combination beside (slice, twist) and (slice, flip); taking the max of
// all three prunes the phase-1 tree by ~55% (measured on the practice set:
// the d1=12 tree of i006 UD falls from 21.9M nodes to 10.3M), because the
// twist and flip constraints interfere and neither table alone sees it.
// The table builds in ~0.6s by breadth-first search over 2187 * 2048 states.
let P2_CP: Uint8Array; // [cp * 24 + slicePerm]
let P2_EP: Uint8Array; // [ep8 * 24 + slicePerm]

function bfsFill(
  size: number,
  start: number,
  next: (state: number, move: number) => number,
  moveCount: number,
): Uint8Array {
  const dist = new Uint8Array(size).fill(255);
  const queue = new Int32Array(size);
  let head = 0;
  let tail = 0;
  dist[start] = 0;
  queue[tail++] = start;
  while (head < tail) {
    const s = queue[head++];
    const d = dist[s];
    for (let m = 0; m < moveCount; m++) {
      const ns = next(s, m);
      if (dist[ns] === 255) {
        dist[ns] = d + 1;
        queue[tail++] = ns;
      }
    }
  }
  return dist;
}

function buildPruningTables(): void {
  P1_TWIST = bfsFill(
    495 * 2187,
    0,
    (s, m) => (SLICE_MOVE[((s / 2187) | 0) * 18 + m] * 2187) + TWIST_MOVE[(s % 2187) * 18 + m],
    18,
  );
  P1_FLIP = bfsFill(
    495 * 2048,
    0,
    (s, m) => (SLICE_MOVE[((s / 2048) | 0) * 18 + m] * 2048) + FLIP_MOVE[(s % 2048) * 18 + m],
    18,
  );
  P1_TF = bfsFill(
    2187 * 2048,
    0,
    (s, m) => TWIST_MOVE[((s / 2048) | 0) * 18 + m] * 2048 + FLIP_MOVE[(s % 2048) * 18 + m],
    18,
  );
  P2_CP = bfsFill(
    40320 * 24,
    0,
    (s, k) => CP_MOVE[((s / 24) | 0) * 10 + k] * 24 + SLICEPERM_MOVE[(s % 24) * 10 + k],
    10,
  );
  P2_EP = bfsFill(
    40320 * 24,
    0,
    (s, k) => EP8_MOVE[((s / 24) | 0) * 10 + k] * 24 + SLICEPERM_MOVE[(s % 24) * 10 + k],
    10,
  );
}

// ---------------------------------------------------------------------------
// Search. Everything is budgeted in nodes, never in wall-clock time, so the
// output is a pure function of the input cube.
// ---------------------------------------------------------------------------
const OPP_FACE = [3, 4, 5, 0, 1, 2]; // opposite face of U, R, F, D, L, B

// --- Fast phase-2 lower bound of a phase-1 path (no allocation). ---
// The bound needs only the corner/edge PERMUTATIONS of the cube reached by
// applying path[0..depth) to `cube` (twist/flip/slice are 0 there, by
// construction of a phase-1 solution). Compose the path's moves onto the
// cube's cp/ep in scratch buffers with the BASIC move tables, then rank the
// three coordinates. Doing this with a cloned cube per solution node cost
// ~17s over a full run; this costs about a microsecond each.
const LB2_CP = new Array<number>(8);
const LB2_CP_TMP = new Array<number>(8);
const LB2_EP = new Array<number>(12);
const LB2_EP_TMP = new Array<number>(12);
const LB2_SP4 = new Array<number>(4);

// Factorial rank of the first n entries of p (no allocation).
function permRankN(p: number[], n: number): number {
  let r = 0;
  for (let i = 0; i < n; i++) {
    let smaller = 0;
    for (let j = i + 1; j < n; j++) if (p[j] < p[i]) smaller++;
    r += smaller * FACT[n - 1 - i];
  }
  return r;
}

function lb2OfPath(cube: Cube, path: number[], depth: number): number {
  for (let i = 0; i < 8; i++) LB2_CP[i] = cube.cp[i];
  for (let i = 0; i < 12; i++) LB2_EP[i] = cube.ep[i];
  for (let d = 0; d < depth; d++) {
    const m = path[d];
    const b = BASIC[(m / 3) | 0];
    const times = (m % 3) + 1;
    for (let k = 0; k < times; k++) {
      for (let i = 0; i < 8; i++) LB2_CP_TMP[i] = LB2_CP[b.cp[i]];
      for (let i = 0; i < 8; i++) LB2_CP[i] = LB2_CP_TMP[i];
      for (let i = 0; i < 12; i++) LB2_EP_TMP[i] = LB2_EP[b.ep[i]];
      for (let i = 0; i < 12; i++) LB2_EP[i] = LB2_EP_TMP[i];
    }
  }
  LB2_SP4[0] = LB2_EP[8] - 8;
  LB2_SP4[1] = LB2_EP[9] - 8;
  LB2_SP4[2] = LB2_EP[10] - 8;
  LB2_SP4[3] = LB2_EP[11] - 8;
  const sp = permRankN(LB2_SP4, 4);
  return Math.max(
    P2_CP[permRankN(LB2_CP, 8) * 24 + sp],
    P2_EP[permRankN(LB2_EP, 8) * 24 + sp],
  );
}

interface Ctx {
  p1Left: number; // phase-1 nodes left
  p2Left: number; // phase-2 nodes left
  aborted: boolean; // a budget ran out mid-search
  p1SolsTried: number; // phase-1 solutions tried at the current total depth
  p1SolCap: number; // cap on those tries
  capHit: boolean; // the cap was reached: unwind, the next total is more useful
  bestLen: number; // best total solution length found so far (phase 2 tries
  // only shorter ones: limit = min(18, bestLen - 1 - phase1depth))
  p1Sols: number[][]; // phase-1 solutions collected at the current depth
  p2AttemptLeft: number; // nodes left for the current phase-2 attempt
  p2AttemptCut: boolean; // the current phase-2 attempt ran out of its own cap
  p2Len: number; // length of the phase-2 solution just found
  solution: number[] | null;
  onlyDeepest: boolean; // collect only solutions at depth == d1max: shallower
  // ones were already tried at their own depth, so re-collecting them only
  // spends the solution cap on duplicates
  filterLb2: boolean; // keep only solutions whose phase-2 lower bound can
  // still beat bestLen: the cap is then spent on promising solutions only,
  // and the search scans the tree instead of stopping at the first 12000
}

// Phase-2 depth-first search from (cp, ep, sp) with `limit` moves left.
// On success, `path[0..p2Len)` holds the moves and ctx.p2Len is set.
function phase2DFS(
  cp: number, ep: number, sp: number,
  depth: number, limit: number, prevFace: number,
  path: number[], ctx: Ctx,
): boolean {
  if (ctx.p2Left <= 0) {
    ctx.aborted = true;
    return false;
  }
  if (ctx.p2AttemptLeft <= 0) {
    ctx.p2AttemptCut = true;
    return false;
  }
  ctx.p2Left--;
  ctx.p2AttemptLeft--;
  if (cp === 0 && ep === 0 && sp === 0) {
    ctx.p2Len = depth;
    return true;
  }
  if (depth === limit) return false;
  const lb = Math.max(P2_CP[cp * 24 + sp], P2_EP[ep * 24 + sp]);
  if (depth + lb > limit) return false;
  for (let k = 0; k < 10; k++) {
    const m = P2_MOVES[k];
    const fa = (m / 3) | 0;
    if (fa === prevFace) continue;
    if (prevFace >= 0 && fa === OPP_FACE[prevFace] && fa < prevFace) continue;
    path[depth] = m;
    if (
      phase2DFS(
        CP_MOVE[cp * 10 + k], EP8_MOVE[ep * 10 + k], SLICEPERM_MOVE[sp * 10 + k],
        depth + 1, limit, fa, path, ctx,
      )
    ) {
      return true;
    }
    if (ctx.aborted || ctx.p2AttemptCut) return false;
  }
  return false;
}

// Run phase 2 from a cube that is already phase-1 solved. Returns the moves
// (fresh array) or null when none fits in `limit` moves. Each attempt gets
// its own node cap, so one hard state cannot eat the whole budget.
// Iterative deepening from the lower bound up: the first limit that yields a
// solution gives the SHORTEST phase-2 path. A plain DFS with a loose limit
// can return a longer path found earlier in move order (that once cost a
// whole move on a practice cube), so the shortest must be searched for
// explicitly. The node cap is shared across the levels, so one state costs
// at most attemptCap nodes here.
function phase2Search(start: Cube, limit: number, ctx: Ctx, attemptCap: number): number[] | null {
  if (limit < 0) return null;
  const cp0 = cpIdx(start);
  const ep0 = ep8Idx(start);
  const sp0 = slicePermIdx(start);
  const lb0 = Math.max(P2_CP[cp0 * 24 + sp0], P2_EP[ep0 * 24 + sp0]);
  const path = new Array<number>(Math.max(limit, 1));
  ctx.p2AttemptLeft = attemptCap;
  ctx.p2AttemptCut = false;
  for (let L = lb0; L <= limit; L++) {
    const ok = phase2DFS(cp0, ep0, sp0, 0, L, -1, path, ctx);
    if (ok) return path.slice(0, ctx.p2Len);
    if (ctx.aborted || ctx.p2AttemptCut) return null;
  }
  return null;
}

// Phase-1 depth-first search up to depth d1max. Every phase-1-solved state
// it reaches is collected into ctx.p1Sols (up to p1SolCap); the caller tries
// phase 2 on them, most promising first. Returns true when the caller should
// stop (a budget ran out or the per-depth solution cap hit).
function phase1DFS(
  twist: number, flip: number, slice: number,
  depth: number, prevFace: number,
  path: number[], d1max: number,
  cube: Cube, ctx: Ctx,
): boolean {
  if (ctx.aborted || ctx.capHit) return true;
  if (ctx.p1Left <= 0) {
    ctx.aborted = true;
    return true;
  }
  ctx.p1Left--;
  if (twist === 0 && flip === 0 && slice === 0) {
    if (!ctx.onlyDeepest || depth === d1max) {
      let keep = true;
      if (ctx.filterLb2) {
        // A solution can only improve the best when its phase-2 distance
        // fits in the remaining moves; drop the rest before they spend the cap.
        if (lb2OfPath(cube, path, depth) > ctx.bestLen - 1 - depth) keep = false;
      }
      if (keep) {
        if (ctx.p1SolsTried >= ctx.p1SolCap) {
          ctx.capHit = true;
          return true;
        }
        ctx.p1SolsTried++;
        ctx.p1Sols.push(path.slice(0, depth));
      }
    }
  }
  if (depth === d1max) return false;
  const lb = Math.max(
    P1_TWIST[slice * 2187 + twist],
    P1_FLIP[slice * 2048 + flip],
    P1_TF[twist * 2048 + flip],
  );
  if (depth + lb > d1max) return false;
  for (let m = 0; m < 18; m++) {
    const fa = (m / 3) | 0;
    if (fa === prevFace) continue;
    if (prevFace >= 0 && fa === OPP_FACE[prevFace] && fa < prevFace) continue;
    path[depth] = m;
    if (
      phase1DFS(
        TWIST_MOVE[twist * 18 + m], FLIP_MOVE[flip * 18 + m], SLICE_MOVE[slice * 18 + m],
        depth + 1, fa, path, d1max, cube, ctx,
      )
    ) {
      return true;
    }
  }
  return false;
}

// Try phase 2 on the phase-1 solutions collected at one depth, most promising
// first (smallest depth + phase-2 lower bound). Keeps only shorter complete
// solutions in ctx.bestLen/solution.
function tryPhase2Sols(cube: Cube, ctx: Ctx, attemptCap: number): void {
  const scored: { moves: number[]; key: number }[] = [];
  for (const p1moves of ctx.p1Sols) {
    const mid = cube.clone().apply(p1moves);
    const cp = cpIdx(mid);
    const ep = ep8Idx(mid);
    const sp = slicePermIdx(mid);
    const lb2 = Math.max(P2_CP[cp * 24 + sp], P2_EP[ep * 24 + sp]);
    scored.push({ moves: p1moves, key: p1moves.length + lb2 });
  }
  scored.sort((a, b) => a.key - b.key);
  for (const { moves: p1moves } of scored) {
    const limit = Math.min(18, ctx.bestLen - 1 - p1moves.length);
    if (limit < 0) continue;
    const mid = cube.clone().apply(p1moves);
    const p2 = phase2Search(mid, limit, ctx, attemptCap);
    if (p2 !== null) {
      const sol = p1moves.concat(p2);
      if (sol.length < ctx.bestLen) {
        ctx.bestLen = sol.length;
        ctx.solution = sol;
      }
    }
    if (ctx.aborted) return;
  }
}

// Solve one cube. Phase-1 depth grows from its lower bound to 12; at each
// depth up to p1SolCap phase-1 solutions are collected and tried with phase 2,
// keeping only shorter complete solutions. Falls back to the first phase-1
// solution with a phase-2 limit of 18 (a solution always exists there), so a
// valid answer is always returned.
function solveCube(cube: Cube, p1Budget: number, p2Budget: number, p1SolCap = 12000): number[] {
  const t0 = twistIdx(cube);
  const f0 = flipIdx(cube);
  const s0 = sliceIdx(cube);
  const lb1 = Math.max(P1_TWIST[s0 * 2187 + t0], P1_FLIP[s0 * 2048 + f0]);
  const ctx: Ctx = {
    p1Left: p1Budget, p2Left: p2Budget, aborted: false,
    p1SolsTried: 0, p1SolCap, capHit: false, bestLen: 22,
    p1Sols: [], p2AttemptLeft: 0, p2AttemptCut: false, p2Len: 0, solution: null,
    onlyDeepest: true, filterLb2: true,
  };
  const path = new Array<number>(12);
  for (let d1 = lb1; d1 <= 12 && d1 < ctx.bestLen; d1++) {
    ctx.p1SolsTried = 0;
    ctx.capHit = false;
    ctx.p1Sols = [];
    phase1DFS(t0, f0, s0, 0, -1, path, d1, cube, ctx);
    // A phase-1 budget abort mid-depth still leaves a (promising) partial
    // collection behind: try it before giving up on this depth, instead of
    // throwing the work away.
    const p1Done = ctx.aborted;
    ctx.aborted = false;
    if (ctx.p1Sols.length > 0) tryPhase2Sols(cube, ctx, 400_000);
    if (p1Done || ctx.aborted) break;
  }
  if (ctx.solution !== null) return ctx.solution;
  // Fallback: first phase-1 solution, phase 2 up to 18 moves.
  const fb: Ctx = {
    p1Left: 300_000, p2Left: 2_000_000, aborted: false,
    p1SolsTried: 0, p1SolCap: 40, capHit: false, bestLen: 31,
    p1Sols: [], p2AttemptLeft: 0, p2AttemptCut: false, p2Len: 0, solution: null,
    onlyDeepest: false, filterLb2: false,
  };
  const fbPath = new Array<number>(12);
  phase1DFS(t0, f0, s0, 0, -1, fbPath, 12, cube, fb);
  tryPhase2Sols(cube, fb, 500_000);
  if (fb.solution !== null) return fb.solution;
  // Last resort: re-run the fallback with fresh, larger budgets.
  const fb2: Ctx = {
    p1Left: 1_000_000, p2Left: 10_000_000, aborted: false,
    p1SolsTried: 0, p1SolCap: 200, capHit: false, bestLen: 31,
    p1Sols: [], p2AttemptLeft: 0, p2AttemptCut: false, p2Len: 0, solution: null,
    onlyDeepest: false, filterLb2: false,
  };
  phase1DFS(t0, f0, s0, 0, -1, fbPath, 12, cube, fb2);
  tryPhase2Sols(cube, fb2, 2_000_000);
  if (fb2.solution !== null) return fb2.solution;
  throw new Error('no solution found');
}

// One targeted phase-1 depth-13 scan. The ordinary solveCube only goes to
// depth 12; a depth-13 scan is the only place a shorter solution can still
// hide, but its tree is ~90M nodes, so it runs only on the single most
// promising axis of a cube that is still above 17 moves, and only while the
// shared node budget below lasts. Only solutions at depth 13 are collected
// (onlyDeepest), filtered to those whose phase-2 lower bound can still beat
// bestLen. Returns the best solution found (or null) and the phase-1 nodes
// spent, so the caller can charge the shared budget.
function solveCubeDeep(
  cube: Cube, bestLen: number, p1Budget: number,
): { sol: number[] | null; used: number } {
  const t0 = twistIdx(cube);
  const f0 = flipIdx(cube);
  const s0 = sliceIdx(cube);
  const ctx: Ctx = {
    p1Left: p1Budget, p2Left: 10_000_000, aborted: false,
    p1SolsTried: 0, p1SolCap: 20000, capHit: false, bestLen,
    p1Sols: [], p2AttemptLeft: 0, p2AttemptCut: false, p2Len: 0, solution: null,
    onlyDeepest: true, filterLb2: true,
  };
  const path = new Array<number>(13);
  phase1DFS(t0, f0, s0, 0, -1, path, 13, cube, ctx);
  const used = p1Budget - ctx.p1Left;
  ctx.aborted = false;
  if (ctx.p1Sols.length > 0) tryPhase2Sols(cube, ctx, 400_000);
  return { sol: ctx.solution, used };
}

// ---------------------------------------------------------------------------
// Main: build the tables once, then solve every instance of the set.
// Budgets are fixed node counts per cube, so the run is fully deterministic.
// ---------------------------------------------------------------------------
const P1_BUDGET = 30_000_000; // forward pass; the inverse pass uses 60M / cap 20000
const P2_BUDGET = 10_000_000;
// Shared node budget for the depth-13 scans: at ~17M phase-1 nodes/s the
// whole run stays near 45s of the 60s wall budget. One scan costs ~90M
// nodes, so this funds about two full scans plus a partial third.
let DEEP_LEFT = 240_000_000;
const DEEP_SCAN_CAP = 120_000_000; // most phase-1 nodes one deep scan may spend
const DEEP_MIN_TAKE = 30_000_000; // skip a scan when less than this is left
// Once a cube is solved in 17 moves or fewer, the remaining axes almost never
// improve it (checked on the practice set: no later axis ever beat a <=17),
// so stop there and save the wall time for cubes that are still far from a
// good solution. This keeps the whole run inside the 60s budget.
const STOP_LEN = 17;

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

buildMoveTables();
buildPruningTables();

for (const id of readdirSync(I).sort()) {
  const text = readFileSync(join(I, id, 'cube.txt'), 'utf8').trim();
  const cube = Cube.fromFacelets(text);
  if (cube === null) throw new Error(`${id}/cube.txt names no cube`);
  // Three phase-1 axes: the two-phase optimum depends on which axis is the
  // slice axis, so solve the cube rotated onto each axis and keep the best.
  // Every candidate is checked by applying it to the original cube.
  let best: number[] | null = null;
  // The axis that found the shortest solution so far (forward, or inverse),
  // for the depth-13 scan: it continues from the most promising state
  // distribution. First axis wins ties, so forward wins a tie.
  let deepRot: { rot: (typeof ROTATIONS)[number]; inv: boolean } | null = null;
  let deepLen = 99;
  for (const rot of ROTATIONS) {
    const rc = Cube.fromFacelets(rotRelabel(text, rot.name, rot.perm));
    if (rc === null) throw new Error(`${id}: rotation ${rot.name} does not parse`);
    const sol = solveCube(rc, P1_BUDGET, P2_BUDGET);
    const unmapped = sol.map((m) => unmapMove(m, rot.moveFace));
    if (!cube.clone().apply(unmapped).isSolved()) {
      throw new Error(`${id}: rotation ${rot.name} produced a wrong solution`);
    }
    if (best === null || unmapped.length < best.length) best = unmapped;
    if (unmapped.length < deepLen) {
      deepLen = unmapped.length;
      deepRot = { rot, inv: false };
    }
    if (best.length <= STOP_LEN) break;
  }
  // Inverse-cube pass, only while the best is still above 18 moves: solve
  // C^-1; the reverse of that solution, with each move inverted, solves C.
  // The inverse search tree differs from the forward one, so it often finds
  // a shorter path the forward pass missed.
  if (best!.length > 18) {
    const inv = cube.inverse();
    for (const rot of ROTATIONS) {
      const rc = Cube.fromFacelets(rotRelabel(inv.toFacelets(), rot.name, rot.perm));
      if (rc === null) throw new Error(`${id}: inverse rotation ${rot.name} does not parse`);
      const sol = solveCube(rc, 60_000_000, P2_BUDGET, 20000);
      const unmapped = sol.map((m) => unmapMove(m, rot.moveFace));
      const conv: number[] = [];
      for (let i = unmapped.length - 1; i >= 0; i--) conv.push(invMove(unmapped[i]));
      if (!cube.clone().apply(conv).isSolved()) {
        throw new Error(`${id}: inverse rotation ${rot.name} produced a wrong solution`);
      }
      if (conv.length < best!.length) best = conv;
      if (conv.length < deepLen) {
        deepLen = conv.length;
        deepRot = { rot, inv: true };
      }
      if (best!.length <= STOP_LEN) break;
    }
  }
  // Depth-13 scan on the most promising axis, while the shared node budget
  // lasts and the cube is still above 17 moves.
  if (best!.length > STOP_LEN && deepRot !== null && DEEP_LEFT > DEEP_MIN_TAKE) {
    const take = Math.min(DEEP_SCAN_CAP, DEEP_LEFT);
    const target = deepRot.inv ? cube.inverse() : cube;
    const rc = Cube.fromFacelets(rotRelabel(target.toFacelets(), deepRot.rot.name, deepRot.rot.perm));
    if (rc === null) throw new Error(`${id}: deep rotation ${deepRot.rot.name} does not parse`);
    const deep = solveCubeDeep(rc, best!.length, take);
    DEEP_LEFT -= deep.used;
    if (deep.sol !== null) {
      const unmapped = deep.sol.map((m) => unmapMove(m, deepRot.rot.moveFace));
      let conv: number[] = unmapped;
      if (deepRot.inv) {
        conv = [];
        for (let i = unmapped.length - 1; i >= 0; i--) conv.push(invMove(unmapped[i]));
      }
      if (!cube.clone().apply(conv).isSolved()) {
        throw new Error(`${id}: deep rotation ${deepRot.rot.name} produced a wrong solution`);
      }
      if (conv.length < best!.length) best = conv;
    }
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), best!.map(moveName).join(' ') + '\n');
}
