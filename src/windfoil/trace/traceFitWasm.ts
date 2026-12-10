// Inline WebAssembly quadratic contour fitter for traceOutline.worker.ts.
// Matches fit.ts + outline.ts (fitContoursView / fitClosedPolyline) for worker WASM execution.

export const WASM_I32 = 0x7f
export const WASM_F32 = 0x7d
export const WASM_F64 = 0x7c
const VOID = 0x40

const OP_BLOCK = 0x02
const OP_LOOP = 0x03
const OP_IF = 0x04
const OP_ELSE = 0x05
const OP_END = 0x0b
const OP_BR = 0x0c
const OP_BR_IF = 0x0d
const OP_RETURN = 0x0f
const OP_CALL = 0x10
const OP_SELECT = 0x1b

const OP_LOCAL_GET = 0x20
const OP_LOCAL_SET = 0x21
const OP_LOCAL_TEE = 0x22

const OP_I32_LOAD = 0x28
const OP_F64_LOAD = 0x2b
const OP_I32_STORE = 0x36
const OP_F32_STORE = 0x38
const OP_F64_STORE = 0x39
const OP_MEM_SIZE = 0x3f
const OP_MEM_GROW = 0x40

const OP_I32_CONST = 0x41
const OP_F64_CONST = 0x44

const OP_I32_EQZ = 0x45
const OP_I32_EQ = 0x46
const OP_I32_NE = 0x47
const OP_I32_LT_S = 0x48
const OP_I32_GT_S = 0x4a
const OP_I32_LE_S = 0x4c
const OP_I32_GE_S = 0x4e

const OP_F64_EQ = 0x61
const OP_F64_NE = 0x62
const OP_F64_LT = 0x63
const OP_F64_GT = 0x64
const OP_F64_LE = 0x65
const OP_F64_GE = 0x66

const OP_I32_ADD = 0x6a
const OP_I32_SUB = 0x6b
const OP_I32_MUL = 0x6c
const OP_I32_AND = 0x71
const OP_I32_OR = 0x72
const OP_I32_SHL = 0x74
const OP_I32_SHR_S = 0x75
const OP_I32_SHR_U = 0x76

const OP_F64_ABS = 0x99
const OP_F64_NEG = 0x9a
const OP_F64_FLOOR = 0x9c
const OP_F64_SQRT = 0x9f
const OP_F64_ADD = 0xa0
const OP_F64_SUB = 0xa1
const OP_F64_MUL = 0xa2
const OP_F64_DIV = 0xa3
const OP_F64_MIN = 0xa4
const OP_F64_MAX = 0xa5

const OP_I32_TRUNC_F64_S = 0xaa
const OP_F32_DEMOTE_F64 = 0xb6
const OP_F64_CONVERT_I32_S = 0xb7

const OFF_META_POLY_LEN = 1040
const OFF_META_STARTS_PTR = 1044
const OFF_META_POLY_PTR = 1048
export const OFF_META_RES_PTR = 1052
export const OFF_META_BBOX = 1056 // 4 * f64 -> 1056..1087

const STEP = 0.5
const INITIAL_PIECE = 32
const MIN_PIECE = 1
const MAX_PIECES = 512
const SMOOTHING = 1e-4
const MERGE_STRAIGHT = Math.sin((5 * Math.PI) / 180)
const MERGE_STRAIGHT_SQ = MERGE_STRAIGHT * MERGE_STRAIGHT
const CORNER_ANGLE = (45 * Math.PI) / 180
const CORNER_WINDOW = 3
const CORNER_SHARPNESS = 0.72
const CORNER_TRIM = 1
const CORNER_REACH = 1.5
const CORNER_REACH_SQ = CORNER_REACH * CORNER_REACH
const TAN_CORNER_SQ = Math.tan(CORNER_ANGLE - 1e-7) ** 2
const MAX_WASM_PAGES = 1024

// Fixed byte offsets inside fitScratch (total 103232 bytes, 8-byte aligned).
const FS_MAT = 0 // 2576 * 8 = 20608
const FS_RHS = 20608 // 2064 * 8 = 16512
const FS_RATIO = 37120 // 520 * 8 = 4160
const FS_ERR = 41280 // 520 * 8 = 4160
const FS_KNOTS = 45440 // 520 * 8 = 4160
const FS_NEXT_KNOTS = 49600 // 520 * 8 = 4160
const FS_QUADS = 53760 // 3080 * 8 = 24640
const FS_POLY = 78400 // 3080 * 8 = 24640
const FS_CAND = 103040 // 16 * 8 = 128 (cand[0..6], cPoly[6..12], outPtr[12])
const FS_LB = 103168 // 8 * 8 = 64
const FS_TOTAL = 103232

interface WasmWriter {
  readonly b: number[]
  u8(v: number): void
  u32(v: number): void
  s32(v: number): void
  f64(v: number): void
  bytes(arr: readonly number[]): void
}

const f64TmpAb = new ArrayBuffer(8)
const f64TmpView = new DataView(f64TmpAb)
const f64TmpBytes = new Uint8Array(f64TmpAb)

class Fn {
  readonly b: number[] = []
  private readonly locals: number[] = []
  private depth = 0
  private readonly loopBreaks: number[] = []
  private readonly loopConts: number[] = []

  constructor(private readonly numParams: number) {}

  i32(): number {
    this.locals.push(WASM_I32)
    return this.numParams + this.locals.length - 1
  }
  f64(): number {
    this.locals.push(WASM_F64)
    return this.numParams + this.locals.length - 1
  }
  op(o: number): this {
    this.b.push(o)
    return this
  }
  u32(v: number): this {
    let x = v >>> 0
    while (x >= 0x80) {
      this.b.push((x & 0x7f) | 0x80)
      x >>>= 7
    }
    this.b.push(x)
    return this
  }
  s32(v: number): this {
    let x = v | 0
    for (;;) {
      const byte = x & 0x7f
      x >>= 7
      if ((x === 0 && (byte & 0x40) === 0) || (x === -1 && (byte & 0x40) !== 0)) {
        this.b.push(byte)
        break
      }
      this.b.push(byte | 0x80)
    }
    return this
  }
  ic(v: number): this {
    this.b.push(OP_I32_CONST)
    return this.s32(v)
  }
  fc(v: number): this {
    this.b.push(OP_F64_CONST)
    f64TmpView.setFloat64(0, v, true)
    for (let i = 0; i < 8; i++) this.b.push(f64TmpBytes[i]!)
    return this
  }
  lg(i: number): this {
    this.b.push(OP_LOCAL_GET)
    return this.u32(i)
  }
  ls(i: number): this {
    this.b.push(OP_LOCAL_SET)
    return this.u32(i)
  }
  lt(i: number): this {
    this.b.push(OP_LOCAL_TEE)
    return this.u32(i)
  }
  call(fnIdx: number): this {
    this.b.push(OP_CALL)
    return this.u32(fnIdx)
  }
  mem32(op: number, off = 0): this {
    this.b.push(op)
    this.u32(2)
    return this.u32(off)
  }
  mem64(op: number, off = 0): this {
    this.b.push(op)
    this.u32(3)
    return this.u32(off)
  }
  getF(ptrLocal: number, idxEmit: () => void): this {
    this.lg(ptrLocal)
    idxEmit()
    this.ic(3).op(OP_I32_SHL).op(OP_I32_ADD).mem64(OP_F64_LOAD)
    return this
  }
  getFo(ptrLocal: number, idxLocal: number, off = 0): this {
    this.lg(ptrLocal).lg(idxLocal)
    if (off !== 0) this.ic(off).op(OP_I32_ADD)
    this.ic(3).op(OP_I32_SHL).op(OP_I32_ADD).mem64(OP_F64_LOAD)
    return this
  }
  setF(ptrLocal: number, idxEmit: () => void, valEmit: () => void): this {
    this.lg(ptrLocal)
    idxEmit()
    this.ic(3).op(OP_I32_SHL).op(OP_I32_ADD)
    valEmit()
    this.mem64(OP_F64_STORE)
    return this
  }
  setFo(ptrLocal: number, idxLocal: number, off: number, valEmit: () => void): this {
    this.lg(ptrLocal).lg(idxLocal)
    if (off !== 0) this.ic(off).op(OP_I32_ADD)
    this.ic(3).op(OP_I32_SHL).op(OP_I32_ADD)
    valEmit()
    this.mem64(OP_F64_STORE)
    return this
  }
  addFo(ptrLocal: number, idxEmit: () => void, deltaEmit: () => void): this {
    const addr = this.i32()
    this.lg(ptrLocal)
    idxEmit()
    this.ic(3).op(OP_I32_SHL).op(OP_I32_ADD).lt(addr)
    this.lg(addr).mem64(OP_F64_LOAD)
    deltaEmit()
    this.op(OP_F64_ADD).mem64(OP_F64_STORE)
    return this
  }
  getI(ptrLocal: number, idxEmit: () => void): this {
    this.lg(ptrLocal)
    idxEmit()
    this.ic(2).op(OP_I32_SHL).op(OP_I32_ADD).mem32(OP_I32_LOAD)
    return this
  }
  setI(ptrLocal: number, idxEmit: () => void, valEmit: () => void): this {
    this.lg(ptrLocal)
    idxEmit()
    this.ic(2).op(OP_I32_SHL).op(OP_I32_ADD)
    valEmit()
    this.mem32(OP_I32_STORE)
    return this
  }
  ifVoid(condEmit: () => void, thenEmit: () => void, elseEmit?: () => void): void {
    condEmit()
    this.b.push(OP_IF, VOID)
    this.depth++
    thenEmit()
    if (elseEmit) {
      this.b.push(OP_ELSE)
      elseEmit()
    }
    this.b.push(OP_END)
    this.depth--
  }
  ifVal(ty: number, condEmit: () => void, thenEmit: () => void, elseEmit: () => void): this {
    condEmit()
    this.b.push(OP_IF, ty)
    this.depth++
    thenEmit()
    this.b.push(OP_ELSE)
    elseEmit()
    this.b.push(OP_END)
    this.depth--
    return this
  }
  forLoop(
    initEmit: (() => void) | null,
    condEmit: () => void,
    stepEmit: (() => void) | null,
    bodyEmit: () => void,
  ): void {
    if (initEmit) initEmit()
    this.b.push(OP_BLOCK, VOID)
    this.depth++
    this.loopBreaks.push(this.depth)
    this.b.push(OP_LOOP, VOID)
    this.depth++
    condEmit()
    this.b.push(OP_I32_EQZ, OP_BR_IF)
    this.u32(1)
    this.b.push(OP_BLOCK, VOID)
    this.depth++
    this.loopConts.push(this.depth)
    bodyEmit()
    this.loopConts.pop()
    this.b.push(OP_END)
    this.depth--
    if (stepEmit) stepEmit()
    this.b.push(OP_BR)
    this.u32(0)
    this.b.push(OP_END)
    this.depth--
    this.loopBreaks.pop()
    this.b.push(OP_END)
    this.depth--
  }
  brk(): void {
    const target = this.loopBreaks[this.loopBreaks.length - 1]!
    this.b.push(OP_BR)
    this.u32(this.depth - target)
  }
  brkIf(): void {
    const target = this.loopBreaks[this.loopBreaks.length - 1]!
    this.b.push(OP_BR_IF)
    this.u32(this.depth - target)
  }
  cont(): void {
    const target = this.loopConts[this.loopConts.length - 1]!
    this.b.push(OP_BR)
    this.u32(this.depth - target)
  }
  contIf(): void {
    const target = this.loopConts[this.loopConts.length - 1]!
    this.b.push(OP_BR_IF)
    this.u32(this.depth - target)
  }
  emitTo(code: WasmWriter): void {
    const pairs: [number, number][] = []
    for (const ty of this.locals) {
      const last = pairs[pairs.length - 1]
      if (last?.[1] === ty) last[0]++
      else pairs.push([1, ty])
    }
    const hdr = new Fn(0)
    hdr.u32(pairs.length)
    for (const [cnt, ty] of pairs) hdr.u32(cnt).op(ty)
    code.u32(hdr.b.length + this.b.length + 1)
    code.bytes(hdr.b)
    code.bytes(this.b)
    code.bytes([OP_END])
  }
}

export interface FitWasmMeta {
  readonly types: readonly (readonly [readonly number[], readonly number[]])[]
  readonly funcTypeIndices: readonly number[]
  readonly bodies: readonly Fn[]
  readonly exports: readonly (readonly [string, number])[]
}

/** Emits stepAt(from, len, step) on stack. */
function emitStepAt(f: Fn, fromL: number, lenL: number, stepL: number): void {
  f.lg(fromL)
  f.ifVal(
    WASM_I32,
    () => f.lg(stepL).ic(0).op(OP_I32_LT_S),
    () =>
      f.ifVal(
        WASM_I32,
        () => f.lg(stepL).ic(-3).op(OP_I32_EQ),
        () => f.lg(lenL).ic(1).op(OP_I32_SHR_S),
        () =>
          f.ifVal(
            WASM_I32,
            () => f.lg(stepL).ic(-2).op(OP_I32_EQ),
            () => f.lg(lenL).ic(2).op(OP_I32_SHR_S),
            () => f.lg(lenL).ic(3).op(OP_I32_MUL).ic(2).op(OP_I32_SHR_S),
          ),
      ),
    () => f.lg(stepL),
  )
  f.op(OP_I32_ADD)
}

/** Emits copyQuad(dstPtr, dstOff, srcPtr, srcOff). */
function emitCopyQuad(f: Fn, dstPtr: number, dstOff: number, srcPtr: number, srcOff: number): void {
  for (let k = 0; k < 6; k++) {
    f.setFo(dstPtr, dstOff, k, () => f.getFo(srcPtr, srcOff, k))
  }
}

/** Emits toPoly(qPtr, qo, pPtr, po). */
function emitToPoly(f: Fn, qPtr: number, qo: number, pPtr: number, po: number): void {
  const x0 = f.f64()
  const y0 = f.f64()
  const bx = f.f64()
  const by = f.f64()
  f.getFo(qPtr, qo, 0).ls(x0)
  f.getFo(qPtr, qo, 1).ls(y0)
  f.fc(2).getFo(qPtr, qo, 2).lg(x0).op(OP_F64_SUB).op(OP_F64_MUL).ls(bx)
  f.fc(2).getFo(qPtr, qo, 3).lg(y0).op(OP_F64_SUB).op(OP_F64_MUL).ls(by)
  f.setFo(pPtr, po, 0, () => f.lg(x0))
  f.setFo(pPtr, po, 1, () => f.lg(y0))
  f.setFo(pPtr, po, 2, () => f.lg(bx))
  f.setFo(pPtr, po, 3, () => f.lg(by))
  f.setFo(pPtr, po, 4, () => f.getFo(qPtr, qo, 4).lg(x0).op(OP_F64_SUB).lg(bx).op(OP_F64_SUB))
  f.setFo(pPtr, po, 5, () => f.getFo(qPtr, qo, 5).lg(y0).op(OP_F64_SUB).lg(by).op(OP_F64_SUB))
}

/** Builds all curve-fitting WASM functions starting at `baseFuncIdx` and `baseTypeIdx`. */
export function buildFitWasmFunctions(
  baseFuncIdx: number,
  baseTypeIdx: number,
  msFuncIdx: number,
): FitWasmMeta {
  const types: [readonly number[], readonly number[]][] = []
  const funcTypeIndices: number[] = []
  const bodies: Fn[] = []

  const defFn = (
    params: readonly number[],
    results: readonly number[],
    build: (f: Fn) => void,
  ): number => {
    const typeIdx = baseTypeIdx + types.length
    types.push([params, results])
    const fnIdx = baseFuncIdx + bodies.length
    funcTypeIndices.push(typeIdx)
    const f = new Fn(params.length)
    build(f)
    bodies.push(f)
    return fnIdx
  }

  // ensureMem(endBytes: i32) -> i32
  const fnEnsureMem = defFn([WASM_I32], [WASM_I32], (f) => {
    const needPages = f.i32()
    const curPages = f.i32()
    const growBy = f.i32()
    f.lg(0).ic(65535).op(OP_I32_ADD).ic(16).op(OP_I32_SHR_U).ls(needPages)
    f.op(OP_MEM_SIZE).u32(0).ls(curPages)
    f.ifVoid(
      () => f.lg(needPages).lg(curPages).op(OP_I32_LE_S),
      () => {
        f.ic(1).op(OP_RETURN)
      },
    )
    f.ifVoid(
      () => f.lg(needPages).ic(MAX_WASM_PAGES).op(OP_I32_GT_S),
      () => {
        f.ic(0).op(OP_RETURN)
      },
    )
    f.lg(needPages).lg(curPages).op(OP_I32_SUB).ls(growBy)
    f.ifVoid(
      () => f.lg(curPages).lg(growBy).op(OP_I32_GT_S),
      () => f.lg(curPages).ls(growBy),
    )
    f.ifVoid(
      () => f.lg(curPages).lg(growBy).op(OP_I32_ADD).ic(MAX_WASM_PAGES).op(OP_I32_GT_S),
      () => f.ic(MAX_WASM_PAGES).lg(curPages).op(OP_I32_SUB).ls(growBy),
    )
    f.lg(growBy).op(OP_MEM_GROW).u32(0).ic(0).op(OP_I32_GE_S)
  })

  // clamp01(v: f64) -> f64
  const fnClamp01 = defFn([WASM_F64], [WASM_F64], (f) => {
    f.lg(0).fc(0).op(OP_F64_MAX).fc(1).op(OP_F64_MIN)
  })

  // atan2Abs(y: f64, x: f64) -> f64
  const fnAtan2Abs = defFn([WASM_F64, WASM_F64], [WASM_F64], (f) => {
    const ax = f.f64()
    const ay = f.f64()
    const swap = f.i32()
    const a = f.f64()
    const hi = f.i32()
    const u = f.f64()
    const u2 = f.f64()
    const r = f.f64()
    f.lg(1).op(OP_F64_ABS).ls(ax)
    f.lg(0).op(OP_F64_ABS).ls(ay)
    f.ifVoid(
      () => f.lg(ax).fc(0).op(OP_F64_EQ).lg(ay).fc(0).op(OP_F64_EQ).op(OP_I32_AND),
      () => {
        f.fc(0).op(OP_RETURN)
      },
    )
    f.lg(ay).lg(ax).op(OP_F64_GT).ls(swap)
    f.ifVal(
      WASM_F64,
      () => f.lg(swap),
      () => f.lg(ax).lg(ay).op(OP_F64_DIV),
      () => f.lg(ay).lg(ax).op(OP_F64_DIV),
    ).ls(a)
    f.lg(a).fc(0.2679491924311227).op(OP_F64_GT).ls(hi)
    f.ifVal(
      WASM_F64,
      () => f.lg(hi),
      () =>
        f
          .lg(a)
          .fc(1.7320508075688772)
          .op(OP_F64_MUL)
          .fc(1)
          .op(OP_F64_SUB)
          .lg(a)
          .fc(1.7320508075688772)
          .op(OP_F64_ADD)
          .op(OP_F64_DIV),
      () => f.lg(a),
    )
      .lt(u)
      .lg(u)
      .op(OP_F64_MUL)
      .ls(u2)
    f.fc(-1 / 15)
    for (const c of [1 / 13, -1 / 11, 1 / 9, -1 / 7, 1 / 5, -1 / 3, 1]) {
      f.lg(u2).op(OP_F64_MUL).fc(c).op(OP_F64_ADD)
    }
    f.lg(u).op(OP_F64_MUL).ls(r)
    f.ifVoid(
      () => f.lg(hi),
      () => f.lg(r).fc(0.5235987755982989).op(OP_F64_ADD).ls(r),
    )
    f.ifVoid(
      () => f.lg(swap),
      () =>
        f
          .fc(Math.PI * 0.5)
          .lg(r)
          .op(OP_F64_SUB)
          .ls(r),
    )
    f.ifVal(
      WASM_F64,
      () => f.lg(1).fc(0).op(OP_F64_LT),
      () => f.fc(Math.PI).lg(r).op(OP_F64_SUB),
      () => f.lg(r),
    )
  })

  // wrapIdx(i: i32, n: i32) -> i32
  const fnWrap = defFn([WASM_I32, WASM_I32], [WASM_I32], (f) => {
    f.ifVal(
      WASM_I32,
      () => f.lg(0).ic(0).op(OP_I32_LT_S),
      () => f.lg(0).lg(1).op(OP_I32_ADD),
      () =>
        f.ifVal(
          WASM_I32,
          () => f.lg(0).lg(1).op(OP_I32_GE_S),
          () => f.lg(0).lg(1).op(OP_I32_SUB),
          () => f.lg(0),
        ),
    )
  })

  // segDistSq(px, py, sdx, sdy, invLSq) -> f64
  const fnSegDistSq = defFn([WASM_F64, WASM_F64, WASM_F64, WASM_F64, WASM_F64], [WASM_F64], (f) => {
    const t = f.f64()
    const ex = f.f64()
    const ey = f.f64()
    f.ifVal(
      WASM_F64,
      () => f.lg(4).fc(0).op(OP_F64_GT),
      () =>
        f
          .lg(0)
          .lg(2)
          .op(OP_F64_MUL)
          .lg(1)
          .lg(3)
          .op(OP_F64_MUL)
          .op(OP_F64_ADD)
          .lg(4)
          .op(OP_F64_MUL)
          .call(fnClamp01),
      () => f.fc(0),
    ).ls(t)
    f.lg(0).lg(t).lg(2).op(OP_F64_MUL).op(OP_F64_SUB).ls(ex)
    f.lg(1).lg(t).lg(3).op(OP_F64_MUL).op(OP_F64_SUB).ls(ey)
    f.lg(ex).lg(ex).op(OP_F64_MUL).lg(ey).lg(ey).op(OP_F64_MUL).op(OP_F64_ADD)
  })

  // evalRefineNearSq(px, py, t, x0, y0, bx, by, ax, ay, skip) -> f64
  const fnEvalRefine = defFn(
    [
      WASM_F64,
      WASM_F64,
      WASM_F64,
      WASM_F64,
      WASM_F64,
      WASM_F64,
      WASM_F64,
      WASM_F64,
      WASM_F64,
      WASM_F64,
    ],
    [WASM_F64],
    (f) => {
      const [pPx, pPy, pT, pX0, pY0, pBx, pBy, pAx, pAy, pSkip] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
      const dx0 = f.f64()
      const dy0 = f.f64()
      const ex = f.f64()
      const ey = f.f64()
      const dSq = f.f64()
      const k = f.i32()
      const dx = f.f64()
      const dy = f.f64()
      const slope = f.f64()
      const next = f.f64()
      const evalExEy = () => {
        f.lg(pAx)
          .lg(pT)
          .op(OP_F64_MUL)
          .lg(pBx)
          .op(OP_F64_ADD)
          .lg(pT)
          .op(OP_F64_MUL)
          .lg(dx0)
          .op(OP_F64_ADD)
          .ls(ex)
        f.lg(pAy)
          .lg(pT)
          .op(OP_F64_MUL)
          .lg(pBy)
          .op(OP_F64_ADD)
          .lg(pT)
          .op(OP_F64_MUL)
          .lg(dy0)
          .op(OP_F64_ADD)
          .ls(ey)
        f.lg(ex).lg(ex).op(OP_F64_MUL).lg(ey).lg(ey).op(OP_F64_MUL).op(OP_F64_ADD).ls(dSq)
      }
      f.lg(pX0).lg(pPx).op(OP_F64_SUB).ls(dx0)
      f.lg(pY0).lg(pPy).op(OP_F64_SUB).ls(dy0)
      evalExEy()
      f.ifVoid(
        () => f.lg(dSq).lg(pSkip).op(OP_F64_LE),
        () => {
          f.lg(dSq).op(OP_RETURN)
        },
      )
      f.forLoop(
        () => f.ic(0).ls(k),
        () => f.lg(k).ic(3).op(OP_I32_LT_S),
        () => f.lg(k).ic(1).op(OP_I32_ADD).ls(k),
        () => {
          f.fc(2).lg(pAx).op(OP_F64_MUL).lg(pT).op(OP_F64_MUL).lg(pBx).op(OP_F64_ADD).ls(dx)
          f.fc(2).lg(pAy).op(OP_F64_MUL).lg(pT).op(OP_F64_MUL).lg(pBy).op(OP_F64_ADD).ls(dy)
          f.lg(dx)
            .lg(dx)
            .op(OP_F64_MUL)
            .lg(dy)
            .lg(dy)
            .op(OP_F64_MUL)
            .op(OP_F64_ADD)
            .fc(2)
            .lg(ex)
            .lg(pAx)
            .op(OP_F64_MUL)
            .lg(ey)
            .lg(pAy)
            .op(OP_F64_MUL)
            .op(OP_F64_ADD)
            .op(OP_F64_MUL)
            .op(OP_F64_ADD)
            .ls(slope)
          f.ifVoid(
            () => f.lg(slope).fc(1e-12).op(OP_F64_GT).op(OP_I32_EQZ),
            () => {
              f.lg(dSq).op(OP_RETURN)
            },
          )
          f.lg(pT)
            .lg(ex)
            .lg(dx)
            .op(OP_F64_MUL)
            .lg(ey)
            .lg(dy)
            .op(OP_F64_MUL)
            .op(OP_F64_ADD)
            .lg(slope)
            .op(OP_F64_DIV)
            .op(OP_F64_SUB)
            .call(fnClamp01)
            .ls(next)
          f.ifVoid(
            () => f.lg(next).lg(pT).op(OP_F64_SUB).op(OP_F64_ABS).fc(1e-4).op(OP_F64_LT),
            () => {
              f.lg(dSq).op(OP_RETURN)
            },
          )
          f.lg(next).ls(pT)
          evalExEy()
          f.ifVoid(
            () => f.lg(dSq).lg(pSkip).op(OP_F64_LE),
            () => {
              f.lg(dSq).op(OP_RETURN)
            },
          )
        },
      )
      f.lg(dSq)
    },
  )

  // neighborQuadSq(px, py, pad, quadsPtr, qOff, polyPtr, poOff, guess, skipSq) -> f64
  const fnNeighborQuad = defFn(
    [WASM_F64, WASM_F64, WASM_F64, WASM_I32, WASM_I32, WASM_I32, WASM_I32, WASM_F64, WASM_F64],
    [WASM_F64],
    (f) => {
      const [pPx, pPy, pPad, pQ, pQo, pP, pPo, pGuess, pSkip] = [0, 1, 2, 3, 4, 5, 6, 7, 8]
      const checkAxis = (val: number, off: number) => {
        const a = f.f64()
        const b = f.f64()
        const c = f.f64()
        f.getFo(pQ, pQo, off).ls(a)
        f.getFo(pQ, pQo, off + 2).ls(b)
        f.getFo(pQ, pQo, off + 4).ls(c)
        f.lg(val)
          .lg(a)
          .lg(b)
          .op(OP_F64_MIN)
          .lg(c)
          .op(OP_F64_MIN)
          .lg(pPad)
          .op(OP_F64_SUB)
          .op(OP_F64_LT)
        f.lg(val)
          .lg(a)
          .lg(b)
          .op(OP_F64_MAX)
          .lg(c)
          .op(OP_F64_MAX)
          .lg(pPad)
          .op(OP_F64_ADD)
          .op(OP_F64_GT)
        f.op(OP_I32_OR)
      }
      checkAxis(pPx, 0)
      checkAxis(pPy, 1)
      f.op(OP_I32_OR)
      f.ifVoid(
        () => undefined,
        () => {
          f.fc(Infinity).op(OP_RETURN)
        },
      )
      f.lg(pPx).lg(pPy).lg(pGuess)
      for (let i = 0; i < 6; i++) f.getFo(pP, pPo, i)
      f.lg(pSkip).call(fnEvalRefine)
    },
  )

  // turnAt(qPtr, count, i, reach, minTanSq) -> f64
  const fnTurnAt = defFn([WASM_I32, WASM_I32, WASM_I32, WASM_I32, WASM_F64], [WASM_F64], (f) => {
    const [pQ, pCnt, pI, pReach, pMinTan] = [0, 1, 2, 3, 4]
    const a = f.i32()
    const b = f.i32()
    const c = f.i32()
    const cx = f.f64()
    const cy = f.f64()
    const ux = f.f64()
    const uy = f.f64()
    const vx = f.f64()
    const vy = f.f64()
    const dot = f.f64()
    const cross = f.f64()
    f.lg(pI).lg(pReach).op(OP_I32_SUB).lg(pCnt).call(fnWrap).ic(1).op(OP_I32_SHL).ls(a)
    f.lg(pI).lg(pReach).op(OP_I32_ADD).lg(pCnt).call(fnWrap).ic(1).op(OP_I32_SHL).ls(b)
    f.lg(pI).ic(1).op(OP_I32_SHL).ls(c)
    f.getFo(pQ, c, 0).ls(cx).getFo(pQ, c, 1).ls(cy)
    f.lg(cx).getFo(pQ, a, 0).op(OP_F64_SUB).ls(ux)
    f.lg(cy).getFo(pQ, a, 1).op(OP_F64_SUB).ls(uy)
    f.getFo(pQ, b, 0).lg(cx).op(OP_F64_SUB).ls(vx)
    f.getFo(pQ, b, 1).lg(cy).op(OP_F64_SUB).ls(vy)
    f.lg(ux).lg(vx).op(OP_F64_MUL).lg(uy).lg(vy).op(OP_F64_MUL).op(OP_F64_ADD).ls(dot)
    f.lg(ux).lg(vy).op(OP_F64_MUL).lg(uy).lg(vx).op(OP_F64_MUL).op(OP_F64_SUB).ls(cross)
    f.ifVal(
      WASM_F64,
      () =>
        f
          .lg(dot)
          .fc(0)
          .op(OP_F64_GT)
          .lg(cross)
          .lg(cross)
          .op(OP_F64_MUL)
          .lg(pMinTan)
          .lg(dot)
          .op(OP_F64_MUL)
          .lg(dot)
          .op(OP_F64_MUL)
          .op(OP_F64_LE)
          .op(OP_I32_AND),
      () => f.fc(0),
      () => f.lg(cross).lg(dot).call(fnAtan2Abs),
    )
  })

  // fitLineInto(qPtr, count, start, steps, dir, outPtr, off)
  const fnFitLineInto = defFn(
    [WASM_I32, WASM_I32, WASM_I32, WASM_I32, WASM_I32, WASM_I32, WASM_I32],
    [],
    (f) => {
      const [pQ, pCnt, pStart, pSteps, pDir, pOut, pOff] = [0, 1, 2, 3, 4, 5, 6]
      const idx = f.i32()
      const s0 = f.i32()
      const bx = f.f64()
      const by = f.f64()
      const sx = f.f64()
      const sy = f.f64()
      const sxx = f.f64()
      const sxy = f.f64()
      const syy = f.f64()
      const k = f.i32()
      const ii = f.i32()
      const dx = f.f64()
      const dy = f.f64()
      const invN = f.f64()
      const mx = f.f64()
      const my = f.f64()
      const b = f.f64()
      const d = f.f64()
      const r = f.f64()
      const cs = f.f64()
      const sn = f.f64()
      f.lg(pStart).lg(pCnt).call(fnWrap).lt(idx).ic(1).op(OP_I32_SHL).ls(s0)
      f.getFo(pQ, s0, 0).ls(bx).getFo(pQ, s0, 1).ls(by)
      f.fc(0).ls(sx).fc(0).ls(sy).fc(0).ls(sxx).fc(0).ls(sxy).fc(0).ls(syy)
      f.forLoop(
        () => f.ic(1).ls(k),
        () => f.lg(k).lg(pSteps).op(OP_I32_LE_S),
        () => f.lg(k).ic(1).op(OP_I32_ADD).ls(k),
        () => {
          f.lg(idx)
            .lg(pDir)
            .op(OP_I32_ADD)
            .lg(pCnt)
            .call(fnWrap)
            .lt(idx)
            .ic(1)
            .op(OP_I32_SHL)
            .ls(ii)
          f.getFo(pQ, ii, 0).lg(bx).op(OP_F64_SUB).ls(dx)
          f.getFo(pQ, ii, 1).lg(by).op(OP_F64_SUB).ls(dy)
          f.lg(sx).lg(dx).op(OP_F64_ADD).ls(sx)
          f.lg(sy).lg(dy).op(OP_F64_ADD).ls(sy)
          f.lg(sxx).lg(dx).lg(dx).op(OP_F64_MUL).op(OP_F64_ADD).ls(sxx)
          f.lg(sxy).lg(dx).lg(dy).op(OP_F64_MUL).op(OP_F64_ADD).ls(sxy)
          f.lg(syy).lg(dy).lg(dy).op(OP_F64_MUL).op(OP_F64_ADD).ls(syy)
        },
      )
      f.fc(1).lg(pSteps).ic(1).op(OP_I32_ADD).op(OP_F64_CONVERT_I32_S).op(OP_F64_DIV).ls(invN)
      f.lg(sx).lg(invN).op(OP_F64_MUL).ls(mx)
      f.lg(sy).lg(invN).op(OP_F64_MUL).ls(my)
      f.fc(2).lg(sxy).lg(sx).lg(my).op(OP_F64_MUL).op(OP_F64_SUB).op(OP_F64_MUL).ls(b)
      f.lg(sxx)
        .lg(sx)
        .lg(mx)
        .op(OP_F64_MUL)
        .op(OP_F64_SUB)
        .lg(syy)
        .lg(sy)
        .lg(my)
        .op(OP_F64_MUL)
        .op(OP_F64_SUB)
        .op(OP_F64_SUB)
        .ls(d)
      f.lg(d).lg(d).op(OP_F64_MUL).lg(b).lg(b).op(OP_F64_MUL).op(OP_F64_ADD).op(OP_F64_SQRT).ls(r)
      f.ifVoid(
        () => f.lg(r).fc(1e-30).op(OP_F64_LE),
        () => f.fc(1).ls(cs).fc(0).ls(sn),
        () =>
          f.ifVoid(
            () => f.lg(d).fc(0).op(OP_F64_GE),
            () => {
              f.fc(0.5)
                .fc(1)
                .lg(d)
                .lg(r)
                .op(OP_F64_DIV)
                .op(OP_F64_ADD)
                .op(OP_F64_MUL)
                .op(OP_F64_SQRT)
                .ls(cs)
              f.lg(b).fc(2).lg(r).op(OP_F64_MUL).lg(cs).op(OP_F64_MUL).op(OP_F64_DIV).ls(sn)
            },
            () => {
              f.fc(0.5)
                .fc(1)
                .lg(d)
                .lg(r)
                .op(OP_F64_DIV)
                .op(OP_F64_SUB)
                .op(OP_F64_MUL)
                .op(OP_F64_SQRT)
                .ls(sn)
              f.ifVoid(
                () => f.lg(b).fc(0).op(OP_F64_LT),
                () => f.lg(sn).op(OP_F64_NEG).ls(sn),
              )
              f.ifVoid(
                () => f.lg(b).fc(0).op(OP_F64_EQ),
                () => f.fc(0).ls(cs).fc(1).ls(sn),
                () =>
                  f.lg(b).fc(2).lg(r).op(OP_F64_MUL).lg(sn).op(OP_F64_MUL).op(OP_F64_DIV).ls(cs),
              )
            },
          ),
      )
      f.setFo(pOut, pOff, 0, () => f.lg(bx).lg(mx).op(OP_F64_ADD))
      f.setFo(pOut, pOff, 1, () => f.lg(by).lg(my).op(OP_F64_ADD))
      f.setFo(pOut, pOff, 2, () => f.lg(cs))
      f.setFo(pOut, pOff, 3, () => f.lg(sn))
    },
  )

  // findCorners(qPtr, count, len, sp, turnPtr, idxPtr, coordsPtr, lbPtr) -> i32
  const fnFindCorners = defFn(
    [WASM_I32, WASM_I32, WASM_F64, WASM_F64, WASM_I32, WASM_I32, WASM_I32, WASM_I32],
    [WASM_I32],
    (f) => {
      const [pQ, pCnt, pLen, pSp, pTurn, pIdx, pCoords, pLb] = [0, 1, 2, 3, 4, 5, 6, 7]
      const reach = f.i32()
      const half = f.i32()
      const _rTmp = f.i32()
      const i = f.i32()
      const cCount = f.i32()
      const ti = f.f64()
      const peak = f.i32()
      const k = f.i32()
      const skip = f.i32()
      const acuteSkip = f.i32()
      const acuteReach = f.i32()
      const index = f.i32()
      const ultra = f.i32()
      const cSkip = f.i32()
      const cReach = f.i32()
      const prev = f.i32()
      const next = f.i32()
      const rPrev = f.i32()
      const rNext = f.i32()
      const before = f.i32()
      const after = f.i32()
      const x = f.f64()
      const y = f.f64()
      const adx = f.f64()
      const ady = f.f64()
      const bdx = f.f64()
      const bdy = f.f64()
      const det = f.f64()
      const t = f.f64()
      const dx = f.f64()
      const dy = f.f64()
      const d2 = f.f64()
      const maxR = f.f64()
      const sc = f.f64()

      const roundToI32 = (emitVal: () => void) => {
        emitVal()
        f.fc(0.5).op(OP_F64_ADD).op(OP_F64_FLOOR).op(OP_I32_TRUNC_F64_S)
      }
      const maxI32 = (a: () => void, b: () => void) => {
        const va = f.i32()
        const vb = f.i32()
        a()
        f.ls(va)
        b()
        f.ls(vb)
        f.ifVal(
          WASM_I32,
          () => f.lg(va).lg(vb).op(OP_I32_GT_S),
          () => f.lg(va),
          () => f.lg(vb),
        )
      }
      const minI32 = (a: () => void, b: () => void) => {
        const va = f.i32()
        const vb = f.i32()
        a()
        f.ls(va)
        b()
        f.ls(vb)
        f.ifVal(
          WASM_I32,
          () => f.lg(va).lg(vb).op(OP_I32_LT_S),
          () => f.lg(va),
          () => f.lg(vb),
        )
      }

      maxI32(
        () => f.ic(2),
        () =>
          roundToI32(() =>
            f.fc(CORNER_WINDOW).lg(pLen).fc(8).op(OP_F64_DIV).op(OP_F64_MIN).lg(pSp).op(OP_F64_DIV),
          ),
      )
      f.ls(reach)
      minI32(
        () => f.lg(reach).ic(1).op(OP_I32_SUB),
        () => {
          maxI32(
            () => f.ic(1),
            () => roundToI32(() => f.lg(reach).op(OP_F64_CONVERT_I32_S).fc(0.5).op(OP_F64_MUL)),
          )
          f.ic(1).op(OP_I32_ADD)
        },
      )
      f.ls(half)

      f.ifVoid(
        () => f.lg(pCnt).ic(4).lg(reach).op(OP_I32_MUL).op(OP_I32_LT_S),
        () => {
          f.ic(0).op(OP_RETURN)
        },
      )

      f.forLoop(
        () => f.ic(0).ls(i),
        () => f.lg(i).lg(pCnt).op(OP_I32_LT_S),
        () => f.lg(i).ic(1).op(OP_I32_ADD).ls(i),
        () =>
          f.setF(
            pTurn,
            () => f.lg(i),
            () => f.lg(pQ).lg(pCnt).lg(i).lg(reach).fc(TAN_CORNER_SQ).call(fnTurnAt),
          ),
      )
      f.ic(0).ls(cCount)
      f.forLoop(
        () => f.ic(0).ls(i),
        () => f.lg(i).lg(pCnt).op(OP_I32_LT_S),
        () => f.lg(i).ic(1).op(OP_I32_ADD).ls(i),
        () => {
          f.getFo(pTurn, i, 0).ls(ti)
          f.lg(ti).fc(CORNER_ANGLE).op(OP_F64_LT).contIf()
          f.ic(1).ls(peak)
          f.forLoop(
            () => f.ic(1).ls(k),
            () => f.lg(k).lg(reach).op(OP_I32_LE_S),
            () => f.lg(k).ic(1).op(OP_I32_ADD).ls(k),
            () => {
              f.getF(pTurn, () => f.lg(i).lg(k).op(OP_I32_ADD).lg(pCnt).call(fnWrap))
              f.lg(ti).op(OP_F64_GT)
              f.getF(pTurn, () => f.lg(i).lg(k).op(OP_I32_SUB).lg(pCnt).call(fnWrap))
              f.lg(ti).op(OP_F64_GE).op(OP_I32_OR)
              f.ifVoid(
                () => undefined,
                () => {
                  f.ic(0).ls(peak)
                  f.brk()
                },
              )
            },
          )
          f.ifVoid(
            () =>
              f
                .lg(peak)
                .lg(pQ)
                .lg(pCnt)
                .lg(i)
                .lg(half)
                .fc(0)
                .call(fnTurnAt)
                .fc(CORNER_SHARPNESS)
                .lg(ti)
                .op(OP_F64_MUL)
                .op(OP_F64_GE)
                .op(OP_I32_AND),
            () => {
              f.setI(
                pIdx,
                () => f.lg(cCount),
                () => f.lg(i),
              )
              f.lg(cCount).ic(1).op(OP_I32_ADD).ls(cCount)
            },
          )
        },
      )
      f.ifVoid(
        () => f.lg(cCount).ic(0).op(OP_I32_EQ),
        () => {
          f.ic(0).op(OP_RETURN)
        },
      )

      maxI32(
        () => f.ic(1),
        () => roundToI32(() => f.fc(CORNER_TRIM).lg(pSp).op(OP_F64_DIV)),
      )
      f.ls(skip)
      maxI32(
        () => f.lg(skip),
        () => roundToI32(() => f.fc(2.5).lg(pSp).op(OP_F64_DIV)),
      )
      f.ls(acuteSkip)
      maxI32(
        () => f.lg(reach),
        () => roundToI32(() => f.fc(4).lg(pSp).op(OP_F64_DIV)),
      )
      f.ls(acuteReach)

      f.forLoop(
        () => f.ic(0).ls(index),
        () => f.lg(index).lg(cCount).op(OP_I32_LT_S),
        () => f.lg(index).ic(1).op(OP_I32_ADD).ls(index),
        () => {
          f.getI(pIdx, () => f.lg(index)).ls(i)
          f.getFo(pTurn, i, 0).ls(ti)
          f.lg(ti).fc(2.65).op(OP_F64_GT).ls(ultra)
          f.lg(acuteSkip).lg(skip).lg(ultra).op(OP_SELECT).ls(cSkip)
          f.lg(acuteReach).lg(reach).lg(ultra).op(OP_SELECT).ls(cReach)
          f.getI(pIdx, () =>
            f.ifVal(
              WASM_I32,
              () => f.lg(index).ic(0).op(OP_I32_GT_S),
              () => f.lg(index).ic(1).op(OP_I32_SUB),
              () => f.lg(cCount).ic(1).op(OP_I32_SUB),
            ),
          ).ls(prev)
          f.getI(pIdx, () =>
            f.ifVal(
              WASM_I32,
              () => f.lg(index).ic(1).op(OP_I32_ADD).lg(cCount).op(OP_I32_LT_S),
              () => f.lg(index).ic(1).op(OP_I32_ADD),
              () => f.ic(0),
            ),
          ).ls(next)
          f.ifVal(
            WASM_I32,
            () => f.lg(cCount).ic(1).op(OP_I32_EQ),
            () => f.lg(pCnt),
            () => f.lg(i).lg(prev).op(OP_I32_SUB).lg(pCnt).call(fnWrap),
          ).ls(rPrev)
          f.ifVal(
            WASM_I32,
            () => f.lg(cCount).ic(1).op(OP_I32_EQ),
            () => f.lg(pCnt),
            () => f.lg(next).lg(i).op(OP_I32_SUB).lg(pCnt).call(fnWrap),
          ).ls(rNext)
          minI32(
            () => f.lg(cReach).lg(cSkip).op(OP_I32_ADD),
            () => f.lg(rPrev).ic(1).op(OP_I32_SHR_S),
          )
          f.lg(cSkip).op(OP_I32_SUB).ls(before)
          minI32(
            () => f.lg(cReach).lg(cSkip).op(OP_I32_ADD),
            () => f.lg(rNext).ic(1).op(OP_I32_SHR_S),
          )
          f.lg(cSkip).op(OP_I32_SUB).ls(after)
          f.getF(pQ, () => f.lg(i).ic(1).op(OP_I32_SHL)).ls(x)
          f.getF(pQ, () => f.lg(i).ic(1).op(OP_I32_SHL).ic(1).op(OP_I32_ADD)).ls(y)
          f.ifVoid(
            () => f.lg(before).ic(2).op(OP_I32_GE_S).lg(after).ic(2).op(OP_I32_GE_S).op(OP_I32_AND),
            () => {
              f.lg(pQ)
                .lg(pCnt)
                .lg(i)
                .lg(cSkip)
                .op(OP_I32_SUB)
                .lg(before)
                .ic(-1)
                .lg(pLb)
                .ic(0)
                .call(fnFitLineInto)
              f.lg(pQ)
                .lg(pCnt)
                .lg(i)
                .lg(cSkip)
                .op(OP_I32_ADD)
                .lg(after)
                .ic(1)
                .lg(pLb)
                .ic(4)
                .call(fnFitLineInto)
              f.getF(pLb, () => f.ic(2)).ls(adx)
              f.getF(pLb, () => f.ic(3)).ls(ady)
              f.getF(pLb, () => f.ic(6)).ls(bdx)
              f.getF(pLb, () => f.ic(7)).ls(bdy)
              f.lg(adx).lg(bdy).op(OP_F64_MUL).lg(ady).lg(bdx).op(OP_F64_MUL).op(OP_F64_SUB).ls(det)
              f.ifVoid(
                () => f.lg(det).op(OP_F64_ABS).fc(0.2).op(OP_F64_GT),
                () => {
                  f.getF(pLb, () => f.ic(4))
                    .getF(pLb, () => f.ic(0))
                    .op(OP_F64_SUB)
                    .lg(bdy)
                    .op(OP_F64_MUL)
                    .getF(pLb, () => f.ic(5))
                    .getF(pLb, () => f.ic(1))
                    .op(OP_F64_SUB)
                    .lg(bdx)
                    .op(OP_F64_MUL)
                    .op(OP_F64_SUB)
                    .lg(det)
                    .op(OP_F64_DIV)
                    .ls(t)
                  f.getF(pLb, () => f.ic(0))
                    .lg(adx)
                    .lg(t)
                    .op(OP_F64_MUL)
                    .op(OP_F64_ADD)
                    .lg(x)
                    .op(OP_F64_SUB)
                    .ls(dx)
                  f.getF(pLb, () => f.ic(1))
                    .lg(ady)
                    .lg(t)
                    .op(OP_F64_MUL)
                    .op(OP_F64_ADD)
                    .lg(y)
                    .op(OP_F64_SUB)
                    .ls(dy)
                  f.lg(dx).lg(dx).op(OP_F64_MUL).lg(dy).lg(dy).op(OP_F64_MUL).op(OP_F64_ADD).ls(d2)
                  f.ifVoid(
                    () =>
                      f
                        .lg(d2)
                        .ifVal(
                          WASM_F64,
                          () => f.lg(ultra),
                          () => f.fc(6.25),
                          () => f.fc(CORNER_REACH_SQ),
                        )
                        .op(OP_F64_LE),
                    () => {
                      f.ifVal(
                        WASM_F64,
                        () => f.lg(ultra),
                        () => f.fc(2.2),
                        () =>
                          f.ifVal(
                            WASM_F64,
                            () => f.lg(ti).fc(2.44).op(OP_F64_GT),
                            () => f.fc(CORNER_REACH),
                            () => f.fc(0.75),
                          ),
                      ).ls(maxR)
                      f.ifVal(
                        WASM_F64,
                        () => f.lg(d2).lg(maxR).lg(maxR).op(OP_F64_MUL).op(OP_F64_LE),
                        () => f.fc(1),
                        () => f.lg(maxR).lg(d2).op(OP_F64_SQRT).op(OP_F64_DIV),
                      ).ls(sc)
                      f.lg(x).lg(dx).lg(sc).op(OP_F64_MUL).op(OP_F64_ADD).ls(x)
                      f.lg(y).lg(dy).lg(sc).op(OP_F64_MUL).op(OP_F64_ADD).ls(y)
                    },
                  )
                },
              )
            },
          )
          f.setF(
            pCoords,
            () => f.lg(index).ic(1).op(OP_I32_SHL),
            () => f.lg(x),
          )
          f.setF(
            pCoords,
            () => f.lg(index).ic(1).op(OP_I32_SHL).ic(1).op(OP_I32_ADD),
            () => f.lg(y),
          )
        },
      )
      f.lg(cCount)
    },
  )

  // addEntry(matPtr, st, n, i, j, v)
  const fnAddEntry = defFn(
    [WASM_I32, WASM_I32, WASM_I32, WASM_I32, WASM_I32, WASM_F64],
    [],
    (f) => {
      const [pMat, pSt, pN, pI, pJ, pV] = [0, 1, 2, 3, 4, 5]
      const a = f.i32()
      const b = f.i32()
      f.ifVoid(
        () => f.lg(pI).lg(pJ).op(OP_I32_LT_S),
        () => f.lg(pI).ls(a).lg(pJ).ls(b),
        () => f.lg(pJ).ls(a).lg(pI).ls(b),
      )
      f.addFo(
        pMat,
        () =>
          f.ifVal(
            WASM_I32,
            () => f.lg(b).lg(pN).op(OP_I32_LT_S),
            () => f.lg(b).lg(a).op(OP_I32_SUB).lg(pSt).op(OP_I32_MUL).lg(a).op(OP_I32_ADD),
            () =>
              f.ifVal(
                WASM_I32,
                () => f.lg(b).lg(pN).op(OP_I32_EQ),
                () =>
                  f.ifVal(
                    WASM_I32,
                    () => f.lg(a).lg(pN).op(OP_I32_EQ),
                    () => f.ic(5).lg(pSt).op(OP_I32_MUL),
                    () => f.ic(3).lg(pSt).op(OP_I32_MUL).lg(a).op(OP_I32_ADD),
                  ),
                () =>
                  f.ifVal(
                    WASM_I32,
                    () => f.lg(a).lg(pN).op(OP_I32_GE_S),
                    () =>
                      f
                        .ic(5)
                        .lg(pSt)
                        .op(OP_I32_MUL)
                        .lg(a)
                        .lg(pN)
                        .op(OP_I32_SUB)
                        .ic(1)
                        .op(OP_I32_ADD)
                        .op(OP_I32_ADD),
                    () => f.ic(4).lg(pSt).op(OP_I32_MUL).lg(a).op(OP_I32_ADD),
                  ),
              ),
          ),
        () => f.lg(pV),
      )
    },
  )

  // fitSpline(dataPtr, uPtr, uLen, knotsPtr, m, closed, fxEnd, fyEnd, lxEnd, lyEnd, matPtr, rhsPtr, ratioPtr, quadsPtr)
  const fnFitSpline = defFn(
    [
      WASM_I32,
      WASM_I32,
      WASM_I32,
      WASM_I32,
      WASM_I32,
      WASM_I32,
      WASM_F64,
      WASM_F64,
      WASM_F64,
      WASM_F64,
      WASM_I32,
      WASM_I32,
      WASM_I32,
      WASM_I32,
    ],
    [],
    (f) => {
      const [
        pData,
        pU,
        pULen,
        pKnots,
        pM,
        pClosed,
        pFx,
        pFy,
        pLx,
        pLy,
        pMat,
        pRhs,
        pRatio,
        pQuads,
      ] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]
      const n = f.i32()
      const st = f.i32()
      const d1 = f.i32()
      const d2 = f.i32()
      const bOff = f.i32()
      const matLen = f.i32()
      const rhsLen = f.i32()
      const k = f.i32()
      const idx = f.i32()
      const here = f.f64()
      const before = f.f64()
      const after = f.f64()
      const denom = f.f64()

      f.ifVal(
        WASM_I32,
        () => f.lg(pClosed),
        () => f.lg(pM).ic(2).op(OP_I32_SUB),
        () => f.lg(pM),
      ).ls(n)
      f.lg(pM).ic(2).op(OP_I32_ADD).lt(st).ls(d1)
      f.ic(2).lg(st).op(OP_I32_MUL).ls(d2)
      f.ic(5).lg(st).op(OP_I32_MUL).ls(bOff)
      f.ifVal(
        WASM_I32,
        () => f.lg(pClosed),
        () => f.lg(bOff).ic(3).op(OP_I32_ADD),
        () => f.ic(3).lg(st).op(OP_I32_MUL),
      ).ls(matLen)
      f.ifVal(
        WASM_I32,
        () => f.lg(pClosed),
        () => f.ic(4),
        () => f.ic(2),
      )
        .lg(st)
        .op(OP_I32_MUL)
        .ls(rhsLen)
      f.forLoop(
        () => f.ic(0).ls(k),
        () => f.lg(k).lg(matLen).op(OP_I32_LT_S),
        () => f.lg(k).ic(1).op(OP_I32_ADD).ls(k),
        () => f.setFo(pMat, k, 0, () => f.fc(0)),
      )
      f.forLoop(
        () => f.ic(0).ls(k),
        () => f.lg(k).lg(d2).op(OP_I32_LT_S),
        () => f.lg(k).ic(1).op(OP_I32_ADD).ls(k),
        () => f.setFo(pRhs, k, 0, () => f.fc(0)),
      )

      f.forLoop(
        () => f.ic(0).ls(k),
        () => f.lg(k).lg(pM).op(OP_I32_LE_S),
        () => f.lg(k).ic(1).op(OP_I32_ADD).ls(k),
        () => {
          f.ifVal(
            WASM_I32,
            () => f.lg(k).lg(pM).op(OP_I32_LT_S),
            () => f.lg(k),
            () => f.lg(pM).ic(1).op(OP_I32_SUB),
          ).ls(idx)
          f.getFo(pKnots, idx, 1).getFo(pKnots, idx, 0).op(OP_F64_SUB).ls(here)
          f.ifVal(
            WASM_F64,
            () => f.lg(k).ic(0).op(OP_I32_GT_S),
            () => f.getFo(pKnots, k, 0).getFo(pKnots, k, -1).op(OP_F64_SUB),
            () =>
              f.ifVal(
                WASM_F64,
                () => f.lg(pClosed),
                () => f.getFo(pKnots, pM, 0).getFo(pKnots, pM, -1).op(OP_F64_SUB),
                () => f.fc(0),
              ),
          ).ls(before)
          f.ifVal(
            WASM_F64,
            () => f.lg(k).lg(pM).op(OP_I32_LT_S),
            () => f.lg(here),
            () =>
              f.ifVal(
                WASM_F64,
                () => f.lg(pClosed),
                () =>
                  f
                    .lg(pKnots)
                    .mem64(OP_F64_LOAD, 8)
                    .lg(pKnots)
                    .mem64(OP_F64_LOAD, 0)
                    .op(OP_F64_SUB),
                () => f.fc(0),
              ),
          ).ls(after)
          f.lg(before).lg(after).op(OP_F64_ADD).ls(denom)
          f.setFo(pRatio, k, 0, () =>
            f.ifVal(
              WASM_F64,
              () => f.lg(denom).fc(0).op(OP_F64_NE),
              () => f.lg(after).lg(denom).op(OP_F64_DIV),
              () => f.lg(after),
            ),
          )
        },
      )

      const p = f.i32()
      const i = f.i32()
      const k0 = f.f64()
      const k1 = f.f64()
      const inv = f.f64()
      const hasP = f.i32()
      const hasN = f.i32()
      const r0 = f.f64()
      const omR1 = f.f64()
      const fxW = f.f64()
      const fyW = f.f64()
      const lxW = f.f64()
      const lyW = f.f64()
      const rxP = f.f64()
      const ryP = f.f64()
      const rxC = f.f64()
      const ryC = f.f64()
      const rxN = f.f64()
      const ryN = f.f64()
      const mPP = f.f64()
      const mPC = f.f64()
      const mPN = f.f64()
      const mCC = f.f64()
      const mCN = f.f64()
      const mNN = f.f64()
      const e0 = f.f64()
      const e2 = f.f64()
      const start = f.i32()
      const limit = f.f64()
      const ui = f.f64()
      const s = f.f64()
      const u0 = f.f64()
      const b0 = f.f64()
      const b2 = f.f64()
      const x = f.f64()
      const y = f.f64()
      const wP = f.f64()
      const wN = f.f64()
      const wC = f.f64()
      const d = f.i32()
      const prev = f.i32()
      const next = f.i32()

      f.ic(0).ls(i)
      f.forLoop(
        () => f.ic(0).ls(p),
        () => f.lg(p).lg(pM).op(OP_I32_LT_S),
        () => f.lg(p).ic(1).op(OP_I32_ADD).ls(p),
        () => {
          f.getFo(pKnots, p, 0).ls(k0)
          f.getFo(pKnots, p, 1).ls(k1)
          f.fc(1).lg(k1).lg(k0).op(OP_F64_SUB).op(OP_F64_DIV).ls(inv)
          f.lg(pClosed).lg(p).ic(0).op(OP_I32_GT_S).op(OP_I32_OR).ls(hasP)
          f.lg(pClosed).lg(p).lg(pM).ic(1).op(OP_I32_SUB).op(OP_I32_LT_S).op(OP_I32_OR).ls(hasN)
          f.ifVal(
            WASM_F64,
            () => f.lg(hasP),
            () => f.getFo(pRatio, p, 0),
            () => f.fc(0),
          ).ls(r0)
          f.ifVal(
            WASM_F64,
            () => f.lg(hasN),
            () => f.fc(1).getFo(pRatio, p, 1).op(OP_F64_SUB),
            () => f.fc(0),
          ).ls(omR1)
          f.ifVal(
            WASM_F64,
            () => f.lg(hasP),
            () => f.fc(0),
            () => f.lg(pFx),
          ).ls(fxW)
          f.ifVal(
            WASM_F64,
            () => f.lg(hasP),
            () => f.fc(0),
            () => f.lg(pFy),
          ).ls(fyW)
          f.ifVal(
            WASM_F64,
            () => f.lg(hasN),
            () => f.fc(0),
            () => f.lg(pLx),
          ).ls(lxW)
          f.ifVal(
            WASM_F64,
            () => f.lg(hasN),
            () => f.fc(0),
            () => f.lg(pLy),
          ).ls(lyW)
          f.fc(0).ls(rxP).fc(0).ls(ryP).fc(0).ls(rxC).fc(0).ls(ryC).fc(0).ls(rxN).fc(0).ls(ryN)
          f.fc(0).ls(mPP).fc(0).ls(mPC).fc(0).ls(mPN).fc(0).ls(mCC).fc(0).ls(mCN).fc(0).ls(mNN)
          f.ifVal(
            WASM_F64,
            () => f.lg(hasP),
            () => f.fc(0),
            () => f.fc(1),
          ).ls(e0)
          f.ifVal(
            WASM_F64,
            () => f.lg(hasN),
            () => f.fc(0),
            () => f.fc(1),
          ).ls(e2)
          f.lg(i).ls(start)
          f.ifVal(
            WASM_F64,
            () => f.lg(p).lg(pM).ic(1).op(OP_I32_SUB).op(OP_I32_LT_S),
            () => f.lg(k1),
            () => f.fc(Infinity),
          ).ls(limit)
          f.forLoop(
            () => f.lg(i).ic(1).op(OP_I32_SHL).ls(d),
            () => f.lg(i).lg(pULen).op(OP_I32_LT_S),
            () => {
              f.lg(i).ic(1).op(OP_I32_ADD).ls(i)
              f.lg(d).ic(2).op(OP_I32_ADD).ls(d)
            },
            () => {
              f.getFo(pU, i, 0).lt(ui).lg(limit).op(OP_F64_GE).brkIf()
              f.lg(ui).lg(k0).op(OP_F64_SUB).lg(inv).op(OP_F64_MUL).call(fnClamp01).ls(s)
              f.fc(1).lg(s).op(OP_F64_SUB).ls(u0)
              f.lg(u0).lg(u0).op(OP_F64_MUL).ls(b0)
              f.lg(s).lg(s).op(OP_F64_MUL).ls(b2)
              f.getFo(pData, d, 0)
                .lg(b0)
                .lg(fxW)
                .op(OP_F64_MUL)
                .op(OP_F64_SUB)
                .lg(b2)
                .lg(lxW)
                .op(OP_F64_MUL)
                .op(OP_F64_SUB)
                .ls(x)
              f.getFo(pData, d, 1)
                .lg(b0)
                .lg(fyW)
                .op(OP_F64_MUL)
                .op(OP_F64_SUB)
                .lg(b2)
                .lg(lyW)
                .op(OP_F64_MUL)
                .op(OP_F64_SUB)
                .ls(y)
              f.lg(b0).lg(r0).op(OP_F64_MUL).ls(wP)
              f.lg(b2).lg(omR1).op(OP_F64_MUL).ls(wN)
              f.fc(1)
                .lg(wP)
                .op(OP_F64_SUB)
                .lg(wN)
                .op(OP_F64_SUB)
                .lg(e0)
                .lg(b0)
                .op(OP_F64_MUL)
                .op(OP_F64_SUB)
                .lg(e2)
                .lg(b2)
                .op(OP_F64_MUL)
                .op(OP_F64_SUB)
                .ls(wC)
              f.lg(rxP).lg(wP).lg(x).op(OP_F64_MUL).op(OP_F64_ADD).ls(rxP)
              f.lg(ryP).lg(wP).lg(y).op(OP_F64_MUL).op(OP_F64_ADD).ls(ryP)
              f.lg(rxC).lg(wC).lg(x).op(OP_F64_MUL).op(OP_F64_ADD).ls(rxC)
              f.lg(ryC).lg(wC).lg(y).op(OP_F64_MUL).op(OP_F64_ADD).ls(ryC)
              f.lg(rxN).lg(wN).lg(x).op(OP_F64_MUL).op(OP_F64_ADD).ls(rxN)
              f.lg(ryN).lg(wN).lg(y).op(OP_F64_MUL).op(OP_F64_ADD).ls(ryN)
              f.lg(mPP).lg(wP).lg(wP).op(OP_F64_MUL).op(OP_F64_ADD).ls(mPP)
              f.lg(mPC).lg(wP).lg(wC).op(OP_F64_MUL).op(OP_F64_ADD).ls(mPC)
              f.lg(mPN).lg(wP).lg(wN).op(OP_F64_MUL).op(OP_F64_ADD).ls(mPN)
              f.lg(mCC).lg(wC).lg(wC).op(OP_F64_MUL).op(OP_F64_ADD).ls(mCC)
              f.lg(mCN).lg(wC).lg(wN).op(OP_F64_MUL).op(OP_F64_ADD).ls(mCN)
              f.lg(mNN).lg(wN).lg(wN).op(OP_F64_MUL).op(OP_F64_ADD).ls(mNN)
            },
          )
          f.lg(i).lg(start).op(OP_I32_EQ).contIf()
          f.addFo(
            pRhs,
            () => f.lg(p),
            () => f.lg(rxC),
          )
          f.addFo(
            pRhs,
            () => f.lg(st).lg(p).op(OP_I32_ADD),
            () => f.lg(ryC),
          )
          f.lg(pMat).lg(st).lg(n).lg(p).lg(p).lg(mCC).call(fnAddEntry)
          f.ifVal(
            WASM_I32,
            () => f.lg(p).ic(0).op(OP_I32_GT_S),
            () => f.lg(p).ic(1).op(OP_I32_SUB),
            () => f.lg(pM).ic(1).op(OP_I32_SUB),
          ).ls(prev)
          f.ifVal(
            WASM_I32,
            () => f.lg(p).ic(1).op(OP_I32_ADD).lg(pM).op(OP_I32_LT_S),
            () => f.lg(p).ic(1).op(OP_I32_ADD),
            () => f.ic(0),
          ).ls(next)
          f.ifVoid(
            () => f.lg(hasP),
            () => {
              f.addFo(
                pRhs,
                () => f.lg(prev),
                () => f.lg(rxP),
              )
              f.addFo(
                pRhs,
                () => f.lg(st).lg(prev).op(OP_I32_ADD),
                () => f.lg(ryP),
              )
              f.lg(pMat).lg(st).lg(n).lg(prev).lg(prev).lg(mPP).call(fnAddEntry)
              f.lg(pMat).lg(st).lg(n).lg(prev).lg(p).lg(mPC).call(fnAddEntry)
              f.ifVoid(
                () => f.lg(hasN),
                () => {
                  f.lg(pMat).lg(st).lg(n).lg(prev).lg(next).lg(mPN).call(fnAddEntry)
                },
              )
            },
          )
          f.ifVoid(
            () => f.lg(hasN),
            () => {
              f.addFo(
                pRhs,
                () => f.lg(next),
                () => f.lg(rxN),
              )
              f.addFo(
                pRhs,
                () => f.lg(st).lg(next).op(OP_I32_ADD),
                () => f.lg(ryN),
              )
              f.lg(pMat).lg(st).lg(n).lg(next).lg(next).lg(mNN).call(fnAddEntry)
              f.lg(pMat).lg(st).lg(n).lg(p).lg(next).lg(mCN).call(fnAddEntry)
            },
          )
        },
      )

      const kEnd = f.i32()
      const i0 = f.i32()
      const i2 = f.i32()
      f.ifVoid(
        () => f.lg(pM).ic(3).op(OP_I32_GE_S),
        () => {
          f.ifVal(
            WASM_I32,
            () => f.lg(pClosed),
            () => f.lg(pM),
            () => f.lg(pM).ic(1).op(OP_I32_SUB),
          ).ls(kEnd)
          f.forLoop(
            () =>
              f
                .ifVal(
                  WASM_I32,
                  () => f.lg(pClosed),
                  () => f.ic(0),
                  () => f.ic(1),
                )
                .ls(k),
            () => f.lg(k).lg(kEnd).op(OP_I32_LT_S),
            () => f.lg(k).ic(1).op(OP_I32_ADD).ls(k),
            () => {
              f.ifVal(
                WASM_I32,
                () => f.lg(k).ic(0).op(OP_I32_GT_S),
                () => f.lg(k).ic(1).op(OP_I32_SUB),
                () => f.lg(pM).ic(1).op(OP_I32_SUB),
              ).ls(i0)
              f.ifVal(
                WASM_I32,
                () => f.lg(k).ic(1).op(OP_I32_ADD).lg(pM).op(OP_I32_LT_S),
                () => f.lg(k).ic(1).op(OP_I32_ADD),
                () => f.ic(0),
              ).ls(i2)
              f.lg(pMat).lg(st).lg(n).lg(i0).lg(i0).fc(SMOOTHING).call(fnAddEntry)
              f.lg(pMat)
                .lg(st)
                .lg(n)
                .lg(k)
                .lg(k)
                .fc(4 * SMOOTHING)
                .call(fnAddEntry)
              f.lg(pMat).lg(st).lg(n).lg(i2).lg(i2).fc(SMOOTHING).call(fnAddEntry)
              f.lg(pMat)
                .lg(st)
                .lg(n)
                .lg(i0)
                .lg(k)
                .fc(-2 * SMOOTHING)
                .call(fnAddEntry)
              f.lg(pMat)
                .lg(st)
                .lg(n)
                .lg(k)
                .lg(i2)
                .fc(-2 * SMOOTHING)
                .call(fnAddEntry)
              f.lg(pMat).lg(st).lg(n).lg(i0).lg(i2).fc(SMOOTHING).call(fnAddEntry)
            },
          )
        },
        () =>
          f.ifVoid(
            () =>
              f
                .lg(pM)
                .ic(1)
                .op(OP_I32_EQ)
                .lg(pClosed)
                .op(OP_I32_EQZ)
                .op(OP_I32_AND)
                .getF(pMat, () => f.ic(0))
                .fc(1e-12)
                .op(OP_F64_GT)
                .op(OP_I32_EQZ)
                .op(OP_I32_AND),
            () => {
              f.setF(
                pRhs,
                () => f.ic(0),
                () => f.fc(0.5).lg(pFx).lg(pLx).op(OP_F64_ADD).op(OP_F64_MUL),
              )
              f.setFo(pRhs, d1, 0, () => f.fc(0.5).lg(pFy).lg(pLy).op(OP_F64_ADD).op(OP_F64_MUL))
              f.setF(
                pMat,
                () => f.ic(0),
                () => f.fc(1),
              )
            },
            () =>
              f.forLoop(
                () => f.ic(0).ls(k),
                () => f.lg(k).lg(pM).op(OP_I32_LT_S),
                () => f.lg(k).ic(1).op(OP_I32_ADD).ls(k),
                () =>
                  f.addFo(
                    pMat,
                    () => f.lg(k),
                    () => f.fc(1e-9),
                  ),
              ),
          ),
      )

      const src = f.i32()
      const len = f.i32()
      f.ifVoid(
        () => f.lg(pClosed),
        () => {
          f.ic(3).lg(st).op(OP_I32_MUL).ls(src)
          f.ic(2).lg(st).op(OP_I32_MUL).ls(len)
          f.forLoop(
            () => f.ic(0).ls(k),
            () => f.lg(k).lg(len).op(OP_I32_LT_S),
            () => f.lg(k).ic(1).op(OP_I32_ADD).ls(k),
            () =>
              f.setF(
                pRhs,
                () => f.lg(len).lg(k).op(OP_I32_ADD),
                () => f.getF(pMat, () => f.lg(src).lg(k).op(OP_I32_ADD)),
              ),
          )
        },
      )

      const uOff = f.i32()
      const vOff = f.i32()
      const piv = f.f64()
      const a1 = f.f64()
      const a2 = f.f64()
      const l1 = f.f64()
      const l2 = f.f64()
      const o = f.i32()
      const rk = f.f64()
      f.ic(2).lg(st).op(OP_I32_MUL).ls(uOff)
      f.ic(3).lg(st).op(OP_I32_MUL).ls(vOff)
      f.forLoop(
        () => f.ic(0).ls(k),
        () => f.lg(k).lg(n).op(OP_I32_LT_S),
        () => f.lg(k).ic(1).op(OP_I32_ADD).ls(k),
        () => {
          f.getFo(pMat, k, 0).ls(piv)
          f.ifVoid(
            () => f.lg(piv).op(OP_F64_ABS).fc(1e-14).op(OP_F64_LT),
            () => {
              f.setFo(pMat, k, 0, () => f.fc(0))
              f.setF(
                pMat,
                () => f.lg(d1).lg(k).op(OP_I32_ADD),
                () => f.fc(0),
              )
              f.setF(
                pMat,
                () => f.lg(d2).lg(k).op(OP_I32_ADD),
                () => f.fc(0),
              )
              f.cont()
            },
          )
          f.fc(1).lg(piv).op(OP_F64_DIV).ls(inv)
          f.getF(pMat, () => f.lg(d1).lg(k).op(OP_I32_ADD)).ls(a1)
          f.getF(pMat, () => f.lg(d2).lg(k).op(OP_I32_ADD)).ls(a2)
          f.lg(a1).lg(inv).op(OP_F64_MUL).ls(l1)
          f.lg(a2).lg(inv).op(OP_F64_MUL).ls(l2)
          f.setF(
            pMat,
            () => f.lg(d1).lg(k).op(OP_I32_ADD),
            () => f.lg(l1),
          )
          f.setF(
            pMat,
            () => f.lg(d2).lg(k).op(OP_I32_ADD),
            () => f.lg(l2),
          )
          f.setFo(pMat, k, 0, () => f.lg(inv))
          f.addFo(
            pMat,
            () => f.lg(k).ic(1).op(OP_I32_ADD),
            () => f.lg(l1).lg(a1).op(OP_F64_MUL).op(OP_F64_NEG),
          )
          f.addFo(
            pMat,
            () => f.lg(d1).lg(k).op(OP_I32_ADD).ic(1).op(OP_I32_ADD),
            () => f.lg(l1).lg(a2).op(OP_F64_MUL).op(OP_F64_NEG),
          )
          f.addFo(
            pMat,
            () => f.lg(k).ic(2).op(OP_I32_ADD),
            () => f.lg(l2).lg(a2).op(OP_F64_MUL).op(OP_F64_NEG),
          )
          f.forLoop(
            () => f.ic(0).ls(o),
            () => f.lg(o).lg(rhsLen).op(OP_I32_LT_S),
            () => f.lg(o).lg(st).op(OP_I32_ADD).ls(o),
            () => {
              f.getF(pRhs, () => f.lg(o).lg(k).op(OP_I32_ADD)).ls(rk)
              f.addFo(
                pRhs,
                () => f.lg(o).lg(k).op(OP_I32_ADD).ic(1).op(OP_I32_ADD),
                () => f.lg(l1).lg(rk).op(OP_F64_MUL).op(OP_F64_NEG),
              )
              f.addFo(
                pRhs,
                () => f.lg(o).lg(k).op(OP_I32_ADD).ic(2).op(OP_I32_ADD),
                () => f.lg(l2).lg(rk).op(OP_F64_MUL).op(OP_F64_NEG),
              )
            },
          )
        },
      )

      f.forLoop(
        () => f.lg(n).ic(1).op(OP_I32_SUB).ls(k),
        () => f.lg(k).ic(0).op(OP_I32_GE_S),
        () => f.lg(k).ic(1).op(OP_I32_SUB).ls(k),
        () => {
          f.getFo(pMat, k, 0).ls(inv)
          f.getF(pMat, () => f.lg(d1).lg(k).op(OP_I32_ADD)).ls(l1)
          f.getF(pMat, () => f.lg(d2).lg(k).op(OP_I32_ADD)).ls(l2)
          f.forLoop(
            () => f.ic(0).ls(o),
            () => f.lg(o).lg(rhsLen).op(OP_I32_LT_S),
            () => f.lg(o).lg(st).op(OP_I32_ADD).ls(o),
            () =>
              f.setF(
                pRhs,
                () => f.lg(o).lg(k).op(OP_I32_ADD),
                () =>
                  f.ifVal(
                    WASM_F64,
                    () => f.lg(inv).fc(0).op(OP_F64_EQ),
                    () => f.fc(0),
                    () =>
                      f
                        .getF(pRhs, () => f.lg(o).lg(k).op(OP_I32_ADD))
                        .lg(inv)
                        .op(OP_F64_MUL)
                        .lg(l1)
                        .getF(pRhs, () => f.lg(o).lg(k).op(OP_I32_ADD).ic(1).op(OP_I32_ADD))
                        .op(OP_F64_MUL)
                        .op(OP_F64_SUB)
                        .lg(l2)
                        .getF(pRhs, () => f.lg(o).lg(k).op(OP_I32_ADD).ic(2).op(OP_I32_ADD))
                        .op(OP_F64_MUL)
                        .op(OP_F64_SUB),
                  ),
              ),
          )
        },
      )

      const s00 = f.f64()
      const s01 = f.f64()
      const s11 = f.f64()
      const uo = f.f64()
      const vo = f.f64()
      const det = f.f64()
      const axis = f.i32()
      const aOff = f.i32()
      const rr0 = f.f64()
      const rr1 = f.f64()
      const xu = f.f64()
      const xv = f.f64()
      f.ifVoid(
        () => f.lg(pClosed),
        () => {
          f.getFo(pMat, bOff, 0).ls(s00)
          f.getFo(pMat, bOff, 1).ls(s01)
          f.getFo(pMat, bOff, 2).ls(s11)
          f.forLoop(
            () => f.ic(0).ls(k),
            () => f.lg(k).lg(n).op(OP_I32_LT_S),
            () => f.lg(k).ic(1).op(OP_I32_ADD).ls(k),
            () => {
              f.getF(pMat, () => f.ic(3).lg(st).op(OP_I32_MUL).lg(k).op(OP_I32_ADD)).ls(uo)
              f.getF(pMat, () => f.ic(4).lg(st).op(OP_I32_MUL).lg(k).op(OP_I32_ADD)).ls(vo)
              f.lg(s00)
                .lg(uo)
                .getF(pRhs, () => f.lg(uOff).lg(k).op(OP_I32_ADD))
                .op(OP_F64_MUL)
                .op(OP_F64_SUB)
                .ls(s00)
              f.lg(s01)
                .lg(uo)
                .getF(pRhs, () => f.lg(vOff).lg(k).op(OP_I32_ADD))
                .op(OP_F64_MUL)
                .op(OP_F64_SUB)
                .ls(s01)
              f.lg(s11)
                .lg(vo)
                .getF(pRhs, () => f.lg(vOff).lg(k).op(OP_I32_ADD))
                .op(OP_F64_MUL)
                .op(OP_F64_SUB)
                .ls(s11)
            },
          )
          f.lg(s00).lg(s11).op(OP_F64_MUL).lg(s01).lg(s01).op(OP_F64_MUL).op(OP_F64_SUB).ls(det)
          f.forLoop(
            () => f.ic(0).ls(axis),
            () => f.lg(axis).ic(2).op(OP_I32_LT_S),
            () => f.lg(axis).ic(1).op(OP_I32_ADD).ls(axis),
            () => {
              f.lg(axis).lg(st).op(OP_I32_MUL).ls(aOff)
              f.getF(pRhs, () => f.lg(aOff).lg(n).op(OP_I32_ADD)).ls(rr0)
              f.getF(pRhs, () => f.lg(aOff).lg(n).op(OP_I32_ADD).ic(1).op(OP_I32_ADD)).ls(rr1)
              f.forLoop(
                () => f.ic(0).ls(k),
                () => f.lg(k).lg(n).op(OP_I32_LT_S),
                () => f.lg(k).ic(1).op(OP_I32_ADD).ls(k),
                () => {
                  f.lg(rr0)
                    .getF(pMat, () => f.ic(3).lg(st).op(OP_I32_MUL).lg(k).op(OP_I32_ADD))
                    .getF(pRhs, () => f.lg(aOff).lg(k).op(OP_I32_ADD))
                    .op(OP_F64_MUL)
                    .op(OP_F64_SUB)
                    .ls(rr0)
                  f.lg(rr1)
                    .getF(pMat, () => f.ic(4).lg(st).op(OP_I32_MUL).lg(k).op(OP_I32_ADD))
                    .getF(pRhs, () => f.lg(aOff).lg(k).op(OP_I32_ADD))
                    .op(OP_F64_MUL)
                    .op(OP_F64_SUB)
                    .ls(rr1)
                },
              )
              f.ifVoid(
                () => f.lg(det).op(OP_F64_ABS).fc(1e-24).op(OP_F64_LT),
                () => f.fc(0).ls(xu).fc(0).ls(xv),
                () => {
                  f.lg(rr0)
                    .lg(s11)
                    .op(OP_F64_MUL)
                    .lg(rr1)
                    .lg(s01)
                    .op(OP_F64_MUL)
                    .op(OP_F64_SUB)
                    .lg(det)
                    .op(OP_F64_DIV)
                    .ls(xu)
                  f.lg(s00)
                    .lg(rr1)
                    .op(OP_F64_MUL)
                    .lg(s01)
                    .lg(rr0)
                    .op(OP_F64_MUL)
                    .op(OP_F64_SUB)
                    .lg(det)
                    .op(OP_F64_DIV)
                    .ls(xv)
                },
              )
              f.setF(
                pRhs,
                () => f.lg(aOff).lg(n).op(OP_I32_ADD),
                () => f.lg(xu),
              )
              f.setF(
                pRhs,
                () => f.lg(aOff).lg(n).op(OP_I32_ADD).ic(1).op(OP_I32_ADD),
                () => f.lg(xv),
              )
              f.forLoop(
                () => f.ic(0).ls(k),
                () => f.lg(k).lg(n).op(OP_I32_LT_S),
                () => f.lg(k).ic(1).op(OP_I32_ADD).ls(k),
                () =>
                  f.addFo(
                    pRhs,
                    () => f.lg(aOff).lg(k).op(OP_I32_ADD),
                    () =>
                      f
                        .lg(xu)
                        .getF(pRhs, () => f.lg(uOff).lg(k).op(OP_I32_ADD))
                        .op(OP_F64_MUL)
                        .lg(xv)
                        .getF(pRhs, () => f.lg(vOff).lg(k).op(OP_I32_ADD))
                        .op(OP_F64_MUL)
                        .op(OP_F64_ADD)
                        .op(OP_F64_NEG),
                  ),
              )
            },
          )
        },
      )

      const sx = f.f64()
      const sy = f.f64()
      const rk1 = f.f64()
      const ex = f.f64()
      const ey = f.f64()
      f.ifVal(
        WASM_F64,
        () => f.lg(pClosed),
        () =>
          f
            .lg(pRatio)
            .mem64(OP_F64_LOAD, 0)
            .getFo(pRhs, pM, -1)
            .op(OP_F64_MUL)
            .fc(1)
            .lg(pRatio)
            .mem64(OP_F64_LOAD, 0)
            .op(OP_F64_SUB)
            .getF(pRhs, () => f.ic(0))
            .op(OP_F64_MUL)
            .op(OP_F64_ADD),
        () => f.lg(pFx),
      ).ls(sx)
      f.ifVal(
        WASM_F64,
        () => f.lg(pClosed),
        () =>
          f
            .lg(pRatio)
            .mem64(OP_F64_LOAD, 0)
            .getF(pRhs, () => f.lg(d1).lg(pM).op(OP_I32_ADD).ic(1).op(OP_I32_SUB))
            .op(OP_F64_MUL)
            .fc(1)
            .lg(pRatio)
            .mem64(OP_F64_LOAD, 0)
            .op(OP_F64_SUB)
            .getFo(pRhs, d1, 0)
            .op(OP_F64_MUL)
            .op(OP_F64_ADD),
        () => f.lg(pFy),
      ).ls(sy)

      f.forLoop(
        () => f.ic(0).ls(k),
        () => f.lg(k).lg(pM).op(OP_I32_LT_S),
        () => f.lg(k).ic(1).op(OP_I32_ADD).ls(k),
        () => {
          f.lg(k).ic(6).op(OP_I32_MUL).ls(o)
          f.ifVal(
            WASM_I32,
            () => f.lg(k).ic(1).op(OP_I32_ADD).lg(pM).op(OP_I32_LT_S),
            () => f.lg(k).ic(1).op(OP_I32_ADD),
            () => f.ic(0),
          ).ls(next)
          f.getFo(pRatio, k, 1).ls(rk1)
          f.ifVal(
            WASM_F64,
            () =>
              f
                .lg(pClosed)
                .op(OP_I32_EQZ)
                .lg(k)
                .ic(1)
                .op(OP_I32_ADD)
                .lg(pM)
                .op(OP_I32_EQ)
                .op(OP_I32_AND),
            () => f.lg(pLx),
            () =>
              f
                .lg(rk1)
                .getFo(pRhs, k, 0)
                .op(OP_F64_MUL)
                .fc(1)
                .lg(rk1)
                .op(OP_F64_SUB)
                .getFo(pRhs, next, 0)
                .op(OP_F64_MUL)
                .op(OP_F64_ADD),
          ).ls(ex)
          f.ifVal(
            WASM_F64,
            () =>
              f
                .lg(pClosed)
                .op(OP_I32_EQZ)
                .lg(k)
                .ic(1)
                .op(OP_I32_ADD)
                .lg(pM)
                .op(OP_I32_EQ)
                .op(OP_I32_AND),
            () => f.lg(pLy),
            () =>
              f
                .lg(rk1)
                .getF(pRhs, () => f.lg(d1).lg(k).op(OP_I32_ADD))
                .op(OP_F64_MUL)
                .fc(1)
                .lg(rk1)
                .op(OP_F64_SUB)
                .getF(pRhs, () => f.lg(d1).lg(next).op(OP_I32_ADD))
                .op(OP_F64_MUL)
                .op(OP_F64_ADD),
          ).ls(ey)
          f.setFo(pQuads, o, 0, () => f.lg(sx))
          f.setFo(pQuads, o, 1, () => f.lg(sy))
          f.setFo(pQuads, o, 2, () => f.getFo(pRhs, k, 0))
          f.setFo(pQuads, o, 3, () => f.getF(pRhs, () => f.lg(d1).lg(k).op(OP_I32_ADD)))
          f.setFo(pQuads, o, 4, () => f.lg(ex).lt(sx))
          f.setFo(pQuads, o, 5, () => f.lg(ey).lt(sy))
        },
      )
    },
  )

  // evaluateSpan(dataPtr, uPtr, uLen, knotsPtr, m, closed, fx, fy, lx, ly, tol, canSplit, mat, rhs, ratio, quads, poly, err) -> f64
  const fnEvaluateSpan = defFn(
    [
      WASM_I32,
      WASM_I32,
      WASM_I32,
      WASM_I32,
      WASM_I32,
      WASM_I32,
      WASM_F64,
      WASM_F64,
      WASM_F64,
      WASM_F64,
      WASM_F64,
      WASM_I32,
      WASM_I32,
      WASM_I32,
      WASM_I32,
      WASM_I32,
      WASM_I32,
      WASM_I32,
    ],
    [WASM_F64],
    (f) => {
      const [
        pData,
        pU,
        pULen,
        pKnots,
        pM,
        pClosed,
        _pFx,
        _pFy,
        _pLx,
        _pLy,
        pTol,
        pCanSplit,
        pMat,
        pRhs,
        pRatio,
        pQuads,
        pPoly,
        pErr,
      ] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]
      for (let a = 0; a < 10; a++) f.lg(a)
      f.lg(pMat).lg(pRhs).lg(pRatio).lg(pQuads).call(fnFitSpline)
      const k = f.i32()
      const ko = f.i32()
      f.forLoop(
        () => f.ic(0).ls(k),
        () => f.lg(k).lg(pM).op(OP_I32_LT_S),
        () => f.lg(k).ic(1).op(OP_I32_ADD).ls(k),
        () => {
          f.lg(k).ic(6).op(OP_I32_MUL).ls(ko)
          emitToPoly(f, pQuads, ko, pPoly, ko)
          f.setFo(pErr, k, 0, () => f.fc(0))
        },
      )

      const worstSq = f.f64()
      const willSplit = f.i32()
      const tolSq = f.f64()
      const halfTolSq = f.f64()
      const p = f.i32()
      const i = f.i32()
      const k0 = f.f64()
      const k1 = f.f64()
      const splittable = f.i32()
      const limit = f.f64()
      const spanEnd = f.i32()
      const inv = f.f64()
      const po = f.i32()
      const x0 = f.f64()
      const y0 = f.f64()
      const bx = f.f64()
      const by = f.f64()
      const ax = f.f64()
      const ay = f.f64()
      const hasP = f.i32()
      const hasN = f.i32()
      const prevOff = f.i32()
      const nextOff = f.i32()
      const len = f.i32()
      const cur = f.f64()
      const skip = f.f64()
      const step = f.i32()
      const idx = f.i32()
      const t = f.f64()
      const dSq = f.f64()
      const d = f.i32()
      const px = f.f64()
      const py = f.f64()
      const pad = f.f64()
      const candSq = f.f64()

      f.fc(0).ls(worstSq).ic(0).ls(willSplit)
      f.lg(pTol).lg(pTol).op(OP_F64_MUL).ls(tolSq)
      f.fc(0.25).lg(tolSq).op(OP_F64_MUL).ls(halfTolSq)
      f.ic(0).ls(i)
      f.forLoop(
        () => f.ic(0).ls(p),
        () => f.lg(p).lg(pM).op(OP_I32_LT_S),
        () => f.lg(p).ic(1).op(OP_I32_ADD).ls(p),
        () => {
          f.getFo(pKnots, p, 0).ls(k0)
          f.getFo(pKnots, p, 1).ls(k1)
          f.lg(pCanSplit)
            .lg(k1)
            .lg(k0)
            .op(OP_F64_SUB)
            .fc(2 * MIN_PIECE)
            .op(OP_F64_GE)
            .op(OP_I32_AND)
            .ls(splittable)
          f.ifVal(
            WASM_F64,
            () => f.lg(p).lg(pM).ic(1).op(OP_I32_SUB).op(OP_I32_LT_S),
            () => f.lg(k1),
            () => f.fc(Infinity),
          ).ls(limit)
          f.lg(i).ls(spanEnd)
          f.forLoop(
            null,
            () => f.lg(spanEnd).lg(pULen).op(OP_I32_LT_S),
            () => f.lg(spanEnd).ic(1).op(OP_I32_ADD).ls(spanEnd),
            () => {
              f.getFo(pU, spanEnd, 0).lg(limit).op(OP_F64_GE).brkIf()
            },
          )
          f.ifVoid(
            () => f.lg(willSplit).lg(splittable).op(OP_I32_EQZ).op(OP_I32_AND),
            () => {
              f.lg(spanEnd).ls(i)
              f.cont()
            },
          )
          f.fc(1).lg(k1).lg(k0).op(OP_F64_SUB).op(OP_F64_DIV).ls(inv)
          f.lg(p).ic(6).op(OP_I32_MUL).ls(po)
          f.getFo(pPoly, po, 0).ls(x0)
          f.getFo(pPoly, po, 1).ls(y0)
          f.getFo(pPoly, po, 2).ls(bx)
          f.getFo(pPoly, po, 3).ls(by)
          f.getFo(pPoly, po, 4).ls(ax)
          f.getFo(pPoly, po, 5).ls(ay)
          f.lg(p).ic(0).op(OP_I32_GT_S).lg(pClosed).op(OP_I32_OR).ls(hasP)
          f.lg(p).lg(pM).ic(1).op(OP_I32_SUB).op(OP_I32_LT_S).lg(pClosed).op(OP_I32_OR).ls(hasN)
          f.ifVal(
            WASM_I32,
            () => f.lg(p).ic(0).op(OP_I32_GT_S),
            () => f.lg(p).ic(1).op(OP_I32_SUB),
            () => f.lg(pM).ic(1).op(OP_I32_SUB),
          )
            .ic(6)
            .op(OP_I32_MUL)
            .ls(prevOff)
          f.ifVal(
            WASM_I32,
            () => f.lg(p).ic(1).op(OP_I32_ADD).lg(pM).op(OP_I32_LT_S),
            () => f.lg(p).ic(1).op(OP_I32_ADD),
            () => f.ic(0),
          )
            .ic(6)
            .op(OP_I32_MUL)
            .ls(nextOff)
          f.lg(spanEnd).lg(i).op(OP_I32_SUB).ls(len)
          f.fc(0).ls(cur)
          f.lg(tolSq).ls(skip)
          f.forLoop(
            () =>
              f
                .ifVal(
                  WASM_I32,
                  () => f.lg(splittable).lg(len).ic(4).op(OP_I32_GE_S).op(OP_I32_AND),
                  () => f.ic(-3),
                  () => f.ic(0),
                )
                .ls(step),
            () => f.lg(step).lg(len).op(OP_I32_LT_S),
            () => f.lg(step).ic(1).op(OP_I32_ADD).ls(step),
            () => {
              emitStepAt(f, i, len, step)
              f.lt(idx).ic(1).op(OP_I32_SHL).ls(d)
              f.getFo(pData, d, 0).ls(px)
              f.getFo(pData, d, 1).ls(py)
              f.getFo(pU, idx, 0).lg(k0).op(OP_F64_SUB).lg(inv).op(OP_F64_MUL).call(fnClamp01).ls(t)
              f.lg(px)
                .lg(py)
                .lg(t)
                .lg(x0)
                .lg(y0)
                .lg(bx)
                .lg(by)
                .lg(ax)
                .lg(ay)
                .lg(skip)
                .call(fnEvalRefine)
                .ls(dSq)
              f.ifVoid(
                () => f.lg(dSq).lg(skip).op(OP_F64_GT),
                () => {
                  f.ifVoid(
                    () => f.lg(dSq).lg(halfTolSq).op(OP_F64_GT),
                    () => {
                      f.lg(dSq).op(OP_F64_SQRT).ls(pad)
                      f.ifVoid(
                        () => f.lg(hasP).lg(t).fc(0.35).op(OP_F64_LT).op(OP_I32_AND),
                        () => {
                          f.lg(px)
                            .lg(py)
                            .lg(pad)
                            .lg(pQuads)
                            .lg(prevOff)
                            .lg(pPoly)
                            .lg(prevOff)
                            .fc(1)
                            .lg(skip)
                            .call(fnNeighborQuad)
                            .ls(candSq)
                          f.ifVoid(
                            () => f.lg(candSq).lg(dSq).op(OP_F64_LT),
                            () => f.lg(candSq).ls(dSq),
                          )
                        },
                      )
                      f.ifVoid(
                        () =>
                          f
                            .lg(dSq)
                            .lg(skip)
                            .op(OP_F64_GT)
                            .lg(hasN)
                            .op(OP_I32_AND)
                            .lg(t)
                            .fc(0.65)
                            .op(OP_F64_GT)
                            .op(OP_I32_AND),
                        () => {
                          f.lg(px)
                            .lg(py)
                            .lg(pad)
                            .lg(pQuads)
                            .lg(nextOff)
                            .lg(pPoly)
                            .lg(nextOff)
                            .fc(0)
                            .lg(skip)
                            .call(fnNeighborQuad)
                            .ls(candSq)
                          f.ifVoid(
                            () => f.lg(candSq).lg(dSq).op(OP_F64_LT),
                            () => f.lg(candSq).ls(dSq),
                          )
                        },
                      )
                    },
                  )
                  f.ifVoid(
                    () => f.lg(dSq).lg(skip).op(OP_F64_GT),
                    () => {
                      f.lg(dSq).lt(skip).ls(cur)
                      f.ifVoid(
                        () => f.lg(splittable),
                        () => {
                          f.ic(1).ls(willSplit)
                          f.brk()
                        },
                      )
                    },
                  )
                },
              )
            },
          )
          f.lg(spanEnd).ls(i)
          f.setFo(pErr, p, 0, () => f.lg(cur))
          f.ifVoid(
            () => f.lg(cur).lg(worstSq).op(OP_F64_GT),
            () => f.lg(cur).ls(worstSq),
          )
        },
      )
      f.lg(worstSq)
    },
  )

  // tryMergePair(qdPtr, aOff, bOff, candPtr) -> i32
  const fnTryMergePair = defFn([WASM_I32, WASM_I32, WASM_I32, WASM_I32], [WASM_I32], (f) => {
    const [pQd, pA, pB, pOut] = [0, 1, 2, 3]
    const ax0 = f.f64()
    const ay0 = f.f64()
    const bx1 = f.f64()
    const by1 = f.f64()
    const d1x = f.f64()
    const d1y = f.f64()
    const d2x = f.f64()
    const d2y = f.f64()
    const rx = f.f64()
    const ry = f.f64()
    const chordSq = f.f64()
    const det = f.f64()
    const t = f.f64()
    const v = f.f64()
    const cx = f.f64()
    const cy = f.f64()
    const aSq = f.f64()
    const bSq = f.f64()
    const rem = f.f64()
    f.getFo(pQd, pA, 0).ls(ax0)
    f.getFo(pQd, pA, 1).ls(ay0)
    f.getFo(pQd, pB, 4).ls(bx1)
    f.getFo(pQd, pB, 5).ls(by1)
    f.getFo(pQd, pA, 2).lg(ax0).op(OP_F64_SUB).ls(d1x)
    f.getFo(pQd, pA, 3).lg(ay0).op(OP_F64_SUB).ls(d1y)
    f.getFo(pQd, pB, 2).lg(bx1).op(OP_F64_SUB).ls(d2x)
    f.getFo(pQd, pB, 3).lg(by1).op(OP_F64_SUB).ls(d2y)
    f.lg(bx1).lg(ax0).op(OP_F64_SUB).ls(rx)
    f.lg(by1).lg(ay0).op(OP_F64_SUB).ls(ry)
    f.lg(rx).lg(rx).op(OP_F64_MUL).lg(ry).lg(ry).op(OP_F64_MUL).op(OP_F64_ADD).ls(chordSq)
    f.ifVoid(
      () => f.lg(chordSq).fc(1e-18).op(OP_F64_GT).op(OP_I32_EQZ),
      () => {
        f.ic(0).op(OP_RETURN)
      },
    )
    f.lg(d1x).lg(d2y).op(OP_F64_MUL).lg(d1y).lg(d2x).op(OP_F64_MUL).op(OP_F64_SUB).ls(det)
    f.setF(
      pOut,
      () => f.ic(0),
      () => f.lg(ax0),
    )
    f.setF(
      pOut,
      () => f.ic(1),
      () => f.lg(ay0),
    )
    f.setF(
      pOut,
      () => f.ic(4),
      () => f.lg(bx1),
    )
    f.setF(
      pOut,
      () => f.ic(5),
      () => f.lg(by1),
    )
    f.ifVoid(
      () => f.lg(det).op(OP_F64_ABS).fc(1e-12).op(OP_F64_GT),
      () => {
        f.lg(rx)
          .lg(d2y)
          .op(OP_F64_MUL)
          .lg(ry)
          .lg(d2x)
          .op(OP_F64_MUL)
          .op(OP_F64_SUB)
          .lg(det)
          .op(OP_F64_DIV)
          .ls(t)
        f.lg(rx)
          .lg(d1y)
          .op(OP_F64_MUL)
          .lg(ry)
          .lg(d1x)
          .op(OP_F64_MUL)
          .op(OP_F64_SUB)
          .lg(det)
          .op(OP_F64_DIV)
          .ls(v)
        f.ifVoid(
          () => f.lg(t).fc(1e-6).op(OP_F64_GT).lg(v).fc(1e-6).op(OP_F64_GT).op(OP_I32_AND),
          () => {
            f.lg(ax0).lg(d1x).lg(t).op(OP_F64_MUL).op(OP_F64_ADD).ls(cx)
            f.lg(ay0).lg(d1y).lg(t).op(OP_F64_MUL).op(OP_F64_ADD).ls(cy)
            f.lg(cx)
              .lg(ax0)
              .op(OP_F64_SUB)
              .lt(aSq)
              .lg(aSq)
              .op(OP_F64_MUL)
              .lg(cy)
              .lg(ay0)
              .op(OP_F64_SUB)
              .lt(bSq)
              .lg(bSq)
              .op(OP_F64_MUL)
              .op(OP_F64_ADD)
              .ls(aSq)
            f.lg(cx)
              .lg(bx1)
              .op(OP_F64_SUB)
              .lt(bSq)
              .lg(bSq)
              .op(OP_F64_MUL)
              .lg(cy)
              .lg(by1)
              .op(OP_F64_SUB)
              .lt(rem)
              .lg(rem)
              .op(OP_F64_MUL)
              .op(OP_F64_ADD)
              .ls(bSq)
            f.fc(9).lg(chordSq).op(OP_F64_MUL).lg(aSq).op(OP_F64_SUB).lg(bSq).op(OP_F64_SUB).ls(rem)
            f.ifVoid(
              () =>
                f
                  .lg(rem)
                  .fc(0)
                  .op(OP_F64_GE)
                  .fc(4)
                  .lg(aSq)
                  .op(OP_F64_MUL)
                  .lg(bSq)
                  .op(OP_F64_MUL)
                  .lg(rem)
                  .lg(rem)
                  .op(OP_F64_MUL)
                  .op(OP_F64_LE)
                  .op(OP_I32_AND),
              () => {
                f.setF(
                  pOut,
                  () => f.ic(2),
                  () => f.lg(cx),
                )
                f.setF(
                  pOut,
                  () => f.ic(3),
                  () => f.lg(cy),
                )
                f.ic(1).op(OP_RETURN)
              },
            )
          },
        )
      },
    )
    const c1 = f.f64()
    const c2 = f.f64()
    f.ifVoid(
      () => {
        f.lg(d1x)
          .lg(rx)
          .op(OP_F64_MUL)
          .lg(d1y)
          .lg(ry)
          .op(OP_F64_MUL)
          .op(OP_F64_ADD)
          .fc(0)
          .op(OP_F64_GT)
        f.lg(d2x)
          .lg(rx)
          .op(OP_F64_MUL)
          .lg(d2y)
          .lg(ry)
          .op(OP_F64_MUL)
          .op(OP_F64_ADD)
          .fc(0)
          .op(OP_F64_LT)
          .op(OP_I32_AND)
        f.lg(d1x).lg(ry).op(OP_F64_MUL).lg(d1y).lg(rx).op(OP_F64_MUL).op(OP_F64_SUB).ls(c1)
        f.lg(c1)
          .lg(c1)
          .op(OP_F64_MUL)
          .fc(MERGE_STRAIGHT_SQ)
          .lg(d1x)
          .lg(d1x)
          .op(OP_F64_MUL)
          .lg(d1y)
          .lg(d1y)
          .op(OP_F64_MUL)
          .op(OP_F64_ADD)
          .op(OP_F64_MUL)
          .lg(chordSq)
          .op(OP_F64_MUL)
          .op(OP_F64_LE)
          .op(OP_I32_AND)
        f.lg(d2x).lg(ry).op(OP_F64_MUL).lg(d2y).lg(rx).op(OP_F64_MUL).op(OP_F64_SUB).ls(c2)
        f.lg(c2)
          .lg(c2)
          .op(OP_F64_MUL)
          .fc(MERGE_STRAIGHT_SQ)
          .lg(d2x)
          .lg(d2x)
          .op(OP_F64_MUL)
          .lg(d2y)
          .lg(d2y)
          .op(OP_F64_MUL)
          .op(OP_F64_ADD)
          .op(OP_F64_MUL)
          .lg(chordSq)
          .op(OP_F64_MUL)
          .op(OP_F64_LE)
          .op(OP_I32_AND)
      },
      () => {
        f.setF(
          pOut,
          () => f.ic(2),
          () => f.fc(0.5).lg(ax0).lg(bx1).op(OP_F64_ADD).op(OP_F64_MUL),
        )
        f.setF(
          pOut,
          () => f.ic(3),
          () => f.fc(0.5).lg(ay0).lg(by1).op(OP_F64_ADD).op(OP_F64_MUL),
        )
        f.ic(2).op(OP_RETURN)
      },
    )
    f.ic(0)
  })

  // spanSliceErrorSq(dataPtr, uPtr, from, to, uOrigin, invSpan, polyPtr, budgetSq, errorSq) -> f64
  const fnSpanSliceErrorSq = defFn(
    [WASM_I32, WASM_I32, WASM_I32, WASM_I32, WASM_F64, WASM_F64, WASM_I32, WASM_F64, WASM_F64],
    [WASM_F64],
    (f) => {
      const [pData, pU, pFrom, pTo, pOrig, pInv, pPoly, pBudget, pErr] = [0, 1, 2, 3, 4, 5, 6, 7, 8]
      const c0x = f.f64()
      const c0y = f.f64()
      const cbx = f.f64()
      const cby = f.f64()
      const cax = f.f64()
      const cay = f.f64()
      const len = f.i32()
      const step = f.i32()
      const i = f.i32()
      const d = f.i32()
      const t = f.f64()
      const dSq = f.f64()
      f.getF(pPoly, () => f.ic(0)).ls(c0x)
      f.getF(pPoly, () => f.ic(1)).ls(c0y)
      f.getF(pPoly, () => f.ic(2)).ls(cbx)
      f.getF(pPoly, () => f.ic(3)).ls(cby)
      f.getF(pPoly, () => f.ic(4)).ls(cax)
      f.getF(pPoly, () => f.ic(5)).ls(cay)
      f.lg(pTo).lg(pFrom).op(OP_I32_SUB).ls(len)
      f.forLoop(
        () =>
          f
            .ifVal(
              WASM_I32,
              () => f.lg(len).ic(4).op(OP_I32_GE_S),
              () => f.ic(-3),
              () => f.ic(0),
            )
            .ls(step),
        () => f.lg(step).lg(len).op(OP_I32_LT_S),
        () => f.lg(step).ic(1).op(OP_I32_ADD).ls(step),
        () => {
          emitStepAt(f, pFrom, len, step)
          f.lt(i).ic(1).op(OP_I32_SHL).ls(d)
          f.getFo(pU, i, 0).lg(pOrig).op(OP_F64_SUB).lg(pInv).op(OP_F64_MUL).call(fnClamp01).ls(t)
          f.getFo(pData, d, 0)
            .getFo(pData, d, 1)
            .lg(t)
            .lg(c0x)
            .lg(c0y)
            .lg(cbx)
            .lg(cby)
            .lg(cax)
            .lg(cay)
            .lg(pBudget)
            .call(fnEvalRefine)
            .ls(dSq)
          f.ifVoid(
            () => f.lg(dSq).lg(pErr).op(OP_F64_GT),
            () => {
              f.lg(dSq).ls(pErr)
              f.ifVoid(
                () => f.lg(pErr).lg(pBudget).op(OP_F64_GT),
                () => {
                  f.lg(pErr).op(OP_RETURN)
                },
              )
            },
          )
        },
      )
      f.lg(pErr)
    },
  )

  // fitSpan(dataPtr, uPtr, uLen, range, closed, fx, fy, lx, ly, tol, mergeScale, mat, rhs, ratio, quads, poly, err, knots, nextKnots, candPtr) -> i32
  const fnFitSpan = defFn(
    [
      WASM_I32,
      WASM_I32,
      WASM_I32,
      WASM_F64,
      WASM_I32,
      WASM_F64,
      WASM_F64,
      WASM_F64,
      WASM_F64,
      WASM_F64,
      WASM_F64,
      WASM_I32,
      WASM_I32,
      WASM_I32,
      WASM_I32,
      WASM_I32,
      WASM_I32,
      WASM_I32,
      WASM_I32,
      WASM_I32,
    ],
    [WASM_I32],
    (f) => {
      const [
        pData,
        pU,
        pULen,
        pRange,
        pClosed,
        pFx,
        pFy,
        pLx,
        pLy,
        pTol,
        pMergeScale,
        pMat,
        pRhs,
        pRatio,
        pQuads,
        pPoly,
        pErr,
        pKnots,
        pNextKnots,
        pCand,
      ] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
      const minP = f.i32()
      const m = f.i32()
      const step = f.i32()
      const turn = f.f64()
      const ax = f.f64()
      const ay = f.f64()
      const pdx = f.f64()
      const pdy = f.f64()
      const pOk = f.i32()
      const i = f.i32()
      const idx = f.i32()
      const bx = f.f64()
      const by = f.f64()
      const dx = f.f64()
      const dy = f.f64()
      const lSq = f.f64()
      const inv = f.f64()
      const ndx = f.f64()
      const ndy = f.f64()
      const k = f.i32()
      const tolSq = f.f64()
      const worstSq = f.f64()
      const r = f.i32()
      const nLen = f.i32()
      const split = f.i32()
      const u0 = f.i32()
      const k0 = f.f64()
      const k1 = f.f64()
      const u1 = f.i32()
      const mid = f.f64()
      const left = f.i32()
      const uMid = f.f64()
      const nextM = f.i32()
      const tmpPtr = f.i32()

      f.ifVal(
        WASM_I32,
        () => f.lg(pClosed),
        () => f.ic(4),
        () => f.ic(1),
      ).ls(minP)
      f.lg(pRange)
        .fc(INITIAL_PIECE)
        .op(OP_F64_DIV)
        .fc(0.5)
        .op(OP_F64_ADD)
        .op(OP_F64_FLOOR)
        .op(OP_I32_TRUNC_F64_S)
        .ls(m)
      f.ifVoid(
        () => f.lg(m).lg(minP).op(OP_I32_LT_S),
        () => f.lg(minP).ls(m),
      )
      f.ifVoid(
        () => f.lg(pRange).fc(32).op(OP_F64_GT).lg(pULen).ic(8).op(OP_I32_GE_S).op(OP_I32_AND),
        () => {
          f.lg(pULen).ic(3).op(OP_I32_SHR_S).ls(step)
          f.ifVoid(
            () => f.lg(step).ic(1).op(OP_I32_LT_S),
            () => f.ic(1).ls(step),
          )
          f.fc(0).ls(turn)
          f.getF(pData, () => f.ic(0)).ls(ax)
          f.getF(pData, () => f.ic(1)).ls(ay)
          f.fc(0).ls(pdx).fc(0).ls(pdy).ic(0).ls(pOk)
          f.forLoop(
            () => f.lg(step).ls(i),
            () => f.lg(i).lg(pULen).op(OP_I32_LT_S),
            () => f.lg(i).lg(step).op(OP_I32_ADD).ls(i),
            () => {
              f.ifVal(
                WASM_I32,
                () => f.lg(i).lg(step).op(OP_I32_ADD).lg(pULen).op(OP_I32_GE_S),
                () => f.lg(pULen).ic(1).op(OP_I32_SUB),
                () => f.lg(i),
              ).ls(idx)
              f.getF(pData, () => f.lg(idx).ic(1).op(OP_I32_SHL)).ls(bx)
              f.getF(pData, () => f.lg(idx).ic(1).op(OP_I32_SHL).ic(1).op(OP_I32_ADD)).ls(by)
              f.lg(bx).lg(ax).op(OP_F64_SUB).ls(dx)
              f.lg(by).lg(ay).op(OP_F64_SUB).ls(dy)
              f.lg(dx).lg(dx).op(OP_F64_MUL).lg(dy).lg(dy).op(OP_F64_MUL).op(OP_F64_ADD).ls(lSq)
              f.ifVoid(
                () => f.lg(lSq).fc(1e-6).op(OP_F64_GT),
                () => {
                  f.fc(1).lg(lSq).op(OP_F64_SQRT).op(OP_F64_DIV).ls(inv)
                  f.lg(dx).lg(inv).op(OP_F64_MUL).ls(ndx)
                  f.lg(dy).lg(inv).op(OP_F64_MUL).ls(ndy)
                  f.ifVoid(
                    () => f.lg(pOk),
                    () =>
                      f
                        .lg(turn)
                        .fc(2)
                        .fc(1)
                        .lg(pdx)
                        .lg(ndx)
                        .op(OP_F64_MUL)
                        .lg(pdy)
                        .lg(ndy)
                        .op(OP_F64_MUL)
                        .op(OP_F64_ADD)
                        .op(OP_F64_SUB)
                        .op(OP_F64_MUL)
                        .fc(0)
                        .op(OP_F64_MAX)
                        .op(OP_F64_SQRT)
                        .op(OP_F64_ADD)
                        .ls(turn),
                  )
                  f.lg(ndx).ls(pdx).lg(ndy).ls(pdy).ic(1).ls(pOk)
                },
              )
              f.lg(bx).ls(ax).lg(by).ls(ay)
              f.lg(idx).lg(pULen).ic(1).op(OP_I32_SUB).op(OP_I32_EQ).brkIf()
            },
          )
          f.lg(turn)
            .fc(1.45)
            .op(OP_F64_MUL)
            .fc(0.5)
            .op(OP_F64_ADD)
            .op(OP_F64_FLOOR)
            .op(OP_I32_TRUNC_F64_S)
            .ls(idx)
          f.ifVoid(
            () => f.lg(idx).ic(MAX_PIECES).op(OP_I32_GT_S),
            () => f.ic(MAX_PIECES).ls(idx),
          )
          f.ifVoid(
            () => f.lg(idx).lg(m).op(OP_I32_GT_S),
            () => f.lg(idx).ls(m),
          )
        },
      )

      f.forLoop(
        () => f.ic(0).ls(k),
        () => f.lg(k).lg(m).op(OP_I32_LE_S),
        () => f.lg(k).ic(1).op(OP_I32_ADD).ls(k),
        () =>
          f.setFo(pKnots, k, 0, () =>
            f
              .lg(k)
              .op(OP_F64_CONVERT_I32_S)
              .lg(pRange)
              .op(OP_F64_MUL)
              .lg(m)
              .op(OP_F64_CONVERT_I32_S)
              .op(OP_F64_DIV),
          ),
      )
      f.lg(pTol).lg(pTol).op(OP_F64_MUL).ls(tolSq)

      f.forLoop(
        () => f.ic(0).ls(r),
        () => f.ic(1),
        () => f.lg(r).ic(1).op(OP_I32_ADD).ls(r),
        () => {
          f.lg(pData)
            .lg(pU)
            .lg(pULen)
            .lg(pKnots)
            .lg(m)
            .lg(pClosed)
            .lg(pFx)
            .lg(pFy)
            .lg(pLx)
            .lg(pLy)
            .lg(pTol)
          f.lg(r)
            .ic(12)
            .op(OP_I32_LT_S)
            .lg(m)
            .ic(1)
            .op(OP_I32_SHL)
            .ic(MAX_PIECES)
            .op(OP_I32_LE_S)
            .op(OP_I32_AND)
          f.lg(pMat)
            .lg(pRhs)
            .lg(pRatio)
            .lg(pQuads)
            .lg(pPoly)
            .lg(pErr)
            .call(fnEvaluateSpan)
            .ls(worstSq)
          f.lg(r).ic(12).op(OP_I32_EQ).lg(worstSq).lg(tolSq).op(OP_F64_LE).op(OP_I32_OR).brkIf()
          f.ic(0).ls(nLen)
          f.setF(
            pNextKnots,
            () => f.ic(0),
            () => f.getF(pKnots, () => f.ic(0)),
          )
          f.ic(1).ls(nLen).ic(0).ls(split).ic(0).ls(u0)
          f.forLoop(
            () => f.ic(0).ls(k),
            () => f.lg(k).lg(m).op(OP_I32_LT_S),
            () => f.lg(k).ic(1).op(OP_I32_ADD).ls(k),
            () => {
              f.getFo(pKnots, k, 0).ls(k0)
              f.getFo(pKnots, k, 1).ls(k1)
              f.ifVoid(
                () => f.lg(k).lg(m).ic(1).op(OP_I32_SUB).op(OP_I32_LT_S),
                () => {
                  f.lg(u0).ls(u1)
                  f.forLoop(
                    null,
                    () => f.lg(u1).lg(pULen).op(OP_I32_LT_S),
                    () => f.lg(u1).ic(1).op(OP_I32_ADD).ls(u1),
                    () => {
                      f.getFo(pU, u1, 0).lg(k1).op(OP_F64_GE).brkIf()
                    },
                  )
                },
                () => f.lg(pULen).ls(u1),
              )
              f.ifVoid(
                () =>
                  f
                    .getFo(pErr, k, 0)
                    .lg(tolSq)
                    .op(OP_F64_GT)
                    .lg(k1)
                    .lg(k0)
                    .op(OP_F64_SUB)
                    .fc(2 * MIN_PIECE)
                    .op(OP_F64_GE)
                    .op(OP_I32_AND)
                    .lg(u1)
                    .lg(u0)
                    .op(OP_I32_SUB)
                    .ic(3)
                    .op(OP_I32_GE_S)
                    .op(OP_I32_AND),
                () => {
                  f.fc(0.5).lg(k0).lg(k1).op(OP_F64_ADD).op(OP_F64_MUL).ls(mid)
                  f.ic(0).ls(left)
                  f.forLoop(
                    () => f.lg(u0).ls(idx),
                    () => f.lg(idx).lg(u1).op(OP_I32_LT_S),
                    () => f.lg(idx).ic(1).op(OP_I32_ADD).ls(idx),
                    () => {
                      f.getFo(pU, idx, 0).lg(mid).op(OP_F64_GE).brkIf()
                      f.lg(left).ic(1).op(OP_I32_ADD).ls(left)
                    },
                  )
                  f.ifVoid(
                    () =>
                      f
                        .lg(left)
                        .ic(2)
                        .op(OP_I32_GE_S)
                        .lg(u1)
                        .lg(u0)
                        .op(OP_I32_SUB)
                        .lg(left)
                        .op(OP_I32_SUB)
                        .ic(2)
                        .op(OP_I32_GE_S)
                        .op(OP_I32_AND),
                    () => {
                      f.setFo(pNextKnots, nLen, 0, () => f.lg(mid))
                      f.lg(nLen).ic(1).op(OP_I32_ADD).ls(nLen)
                      f.ic(1).ls(split)
                    },
                    () =>
                      f.ifVoid(
                        () => f.lg(u1).lg(u0).op(OP_I32_SUB).ic(4).op(OP_I32_GE_S),
                        () => {
                          f.getF(pU, () =>
                            f
                              .lg(u0)
                              .lg(u1)
                              .lg(u0)
                              .op(OP_I32_SUB)
                              .ic(1)
                              .op(OP_I32_SHR_S)
                              .op(OP_I32_ADD),
                          ).ls(uMid)
                          f.ifVoid(
                            () =>
                              f
                                .lg(uMid)
                                .lg(k0)
                                .op(OP_F64_SUB)
                                .fc(MIN_PIECE)
                                .op(OP_F64_GE)
                                .lg(k1)
                                .lg(uMid)
                                .op(OP_F64_SUB)
                                .fc(MIN_PIECE)
                                .op(OP_F64_GE)
                                .op(OP_I32_AND),
                            () => {
                              f.setFo(pNextKnots, nLen, 0, () => f.lg(uMid))
                              f.lg(nLen).ic(1).op(OP_I32_ADD).ls(nLen)
                              f.ic(1).ls(split)
                            },
                          )
                        },
                      ),
                  )
                },
              )
              f.lg(u1).ls(u0)
              f.setFo(pNextKnots, nLen, 0, () => f.lg(k1))
              f.lg(nLen).ic(1).op(OP_I32_ADD).ls(nLen)
            },
          )
          f.lg(nLen).ic(1).op(OP_I32_SUB).ls(nextM)
          f.lg(split).op(OP_I32_EQZ).lg(nextM).ic(MAX_PIECES).op(OP_I32_GT_S).op(OP_I32_OR).brkIf()
          f.lg(pKnots).ls(tmpPtr).lg(pNextKnots).ls(pKnots).lg(tmpPtr).ls(pNextKnots)
          f.lg(nextM).ls(m)
        },
      )

      const nP = f.i32()
      const bSq = f.f64()
      const low = f.i32()
      const cPoly = f.i32()
      const wr = f.i32()
      const rd = f.i32()
      const live = f.i32()
      const wO = f.i32()
      const rO = f.i32()
      const merged = f.i32()
      const kind = f.i32()
      const b0 = f.f64()
      const b2 = f.f64()
      const hi = f.i32()
      const eSq = f.f64()
      const sdx = f.f64()
      const sdy = f.f64()
      const sLSq = f.f64()
      const midI = f.i32()
      const zeroOff = f.i32()
      f.lg(m).ls(nP)
      f.lg(pTol)
        .lg(pMergeScale)
        .op(OP_F64_MUL)
        .lt(bSq)
        .lg(bSq)
        .op(OP_F64_MUL)
        .lg(worstSq)
        .op(OP_F64_MAX)
        .ls(bSq)
      f.ic(0).ls(low).ic(0).ls(zeroOff)
      f.lg(pCand).ic(48).op(OP_I32_ADD).ls(cPoly)
      f.ic(0).ls(wr).ic(1).ls(rd).lg(nP).ls(live)

      f.forLoop(
        null,
        () => f.lg(rd).lg(nP).op(OP_I32_LT_S).lg(live).lg(minP).op(OP_I32_GT_S).op(OP_I32_AND),
        () => f.lg(rd).ic(1).op(OP_I32_ADD).ls(rd),
        () => {
          f.lg(wr).ic(6).op(OP_I32_MUL).ls(wO)
          f.lg(rd).ic(6).op(OP_I32_MUL).ls(rO)
          f.ic(0).ls(merged)
          f.lg(pQuads).lg(wO).lg(rO).lg(pCand).call(fnTryMergePair).ls(kind)
          f.ifVoid(
            () => f.lg(kind).ic(0).op(OP_I32_NE),
            () => {
              f.getFo(pKnots, wr, 0).ls(b0)
              f.getFo(pKnots, rd, 1).ls(b2)
              f.forLoop(
                null,
                () => f.lg(low).lg(pULen).op(OP_I32_LT_S),
                () => f.lg(low).ic(1).op(OP_I32_ADD).ls(low),
                () => {
                  f.getFo(pU, low, 0).lg(b0).op(OP_F64_GE).brkIf()
                },
              )
              f.lg(low).ls(hi)
              f.forLoop(
                null,
                () => f.lg(hi).lg(pULen).op(OP_I32_LT_S),
                () => f.lg(hi).ic(1).op(OP_I32_ADD).ls(hi),
                () => {
                  f.getFo(pU, hi, 0).lg(b2).op(OP_F64_GE).brkIf()
                },
              )
              f.fc(1).lg(b2).lg(b0).op(OP_F64_SUB).op(OP_F64_DIV).ls(inv)
              emitToPoly(f, pCand, zeroOff, cPoly, zeroOff)
              f.lg(pData)
                .lg(pU)
                .lg(low)
                .lg(hi)
                .lg(b0)
                .lg(inv)
                .lg(cPoly)
                .lg(bSq)
                .fc(0)
                .call(fnSpanSliceErrorSq)
                .ls(eSq)
              f.ifVoid(
                () => f.lg(eSq).lg(bSq).op(OP_F64_GT).lg(kind).ic(1).op(OP_I32_EQ).op(OP_I32_AND),
                () => {
                  f.getF(pCand, () => f.ic(4))
                    .getF(pCand, () => f.ic(0))
                    .op(OP_F64_SUB)
                    .ls(sdx)
                  f.getF(pCand, () => f.ic(5))
                    .getF(pCand, () => f.ic(1))
                    .op(OP_F64_SUB)
                    .ls(sdy)
                  f.lg(sdx)
                    .lg(sdx)
                    .op(OP_F64_MUL)
                    .lg(sdy)
                    .lg(sdy)
                    .op(OP_F64_MUL)
                    .op(OP_F64_ADD)
                    .ls(sLSq)
                  f.lg(low).lg(hi).op(OP_I32_ADD).ic(1).op(OP_I32_SHR_S).ls(midI)
                  f.getF(pData, () => f.lg(midI).ic(1).op(OP_I32_SHL))
                    .getF(pCand, () => f.ic(0))
                    .op(OP_F64_SUB)
                  f.getF(pData, () => f.lg(midI).ic(1).op(OP_I32_SHL).ic(1).op(OP_I32_ADD))
                    .getF(pCand, () => f.ic(1))
                    .op(OP_F64_SUB)
                  f.lg(sdx).lg(sdy)
                  f.ifVal(
                    WASM_F64,
                    () => f.lg(sLSq).fc(1e-18).op(OP_F64_GT),
                    () => f.fc(1).lg(sLSq).op(OP_F64_DIV),
                    () => f.fc(0),
                  )
                  f.call(fnSegDistSq)
                  f.ifVoid(
                    () => f.lg(bSq).op(OP_F64_LE),
                    () => {
                      f.setF(
                        pCand,
                        () => f.ic(2),
                        () =>
                          f
                            .fc(0.5)
                            .getF(pCand, () => f.ic(0))
                            .getF(pCand, () => f.ic(4))
                            .op(OP_F64_ADD)
                            .op(OP_F64_MUL),
                      )
                      f.setF(
                        pCand,
                        () => f.ic(3),
                        () =>
                          f
                            .fc(0.5)
                            .getF(pCand, () => f.ic(1))
                            .getF(pCand, () => f.ic(5))
                            .op(OP_F64_ADD)
                            .op(OP_F64_MUL),
                      )
                      emitToPoly(f, pCand, zeroOff, cPoly, zeroOff)
                      f.lg(pData)
                        .lg(pU)
                        .lg(low)
                        .lg(hi)
                        .lg(b0)
                        .lg(inv)
                        .lg(cPoly)
                        .lg(bSq)
                        .fc(0)
                        .call(fnSpanSliceErrorSq)
                        .ls(eSq)
                    },
                  )
                },
              )
              f.ifVoid(
                () => f.lg(eSq).lg(bSq).op(OP_F64_LE),
                () => {
                  emitCopyQuad(f, pQuads, wO, pCand, zeroOff)
                  f.lg(live).ic(1).op(OP_I32_SUB).ls(live)
                  f.ic(1).ls(merged)
                },
              )
            },
          )
          f.ifVoid(
            () => f.lg(merged).op(OP_I32_EQZ),
            () => {
              f.lg(wr).ic(1).op(OP_I32_ADD).ls(wr)
              f.ifVoid(
                () => f.lg(wr).lg(rd).op(OP_I32_NE),
                () => {
                  const wr6 = f.i32()
                  f.lg(wr).ic(6).op(OP_I32_MUL).ls(wr6)
                  emitCopyQuad(f, pQuads, wr6, pQuads, rO)
                  f.setFo(pKnots, wr, 0, () => f.getFo(pKnots, rd, 0))
                },
              )
            },
          )
        },
      )

      f.ifVoid(
        () => f.lg(rd).lg(nP).op(OP_I32_LT_S),
        () => {
          const tail = f.i32()
          const dstQ = f.i32()
          const srcQ = f.i32()
          const tEnd = f.i32()
          f.lg(nP).lg(rd).op(OP_I32_SUB).ls(tail)
          f.ifVoid(
            () => f.lg(wr).ic(1).op(OP_I32_ADD).lg(rd).op(OP_I32_NE),
            () => {
              f.lg(wr).ic(1).op(OP_I32_ADD).ic(6).op(OP_I32_MUL).ls(dstQ)
              f.lg(rd).ic(6).op(OP_I32_MUL).ls(srcQ)
              f.lg(tail).ic(6).op(OP_I32_MUL).ls(tEnd)
              f.forLoop(
                () => f.ic(0).ls(k),
                () => f.lg(k).lg(tEnd).op(OP_I32_LT_S),
                () => f.lg(k).ic(1).op(OP_I32_ADD).ls(k),
                () =>
                  f.setF(
                    pQuads,
                    () => f.lg(dstQ).lg(k).op(OP_I32_ADD),
                    () => f.getF(pQuads, () => f.lg(srcQ).lg(k).op(OP_I32_ADD)),
                  ),
              )
              f.forLoop(
                () => f.ic(0).ls(k),
                () => f.lg(k).lg(tail).op(OP_I32_LT_S),
                () => f.lg(k).ic(1).op(OP_I32_ADD).ls(k),
                () =>
                  f.setF(
                    pKnots,
                    () => f.lg(wr).ic(1).op(OP_I32_ADD).lg(k).op(OP_I32_ADD),
                    () => f.getF(pKnots, () => f.lg(rd).lg(k).op(OP_I32_ADD)),
                  ),
              )
            },
          )
          f.lg(wr).lg(tail).op(OP_I32_ADD).ls(wr)
        },
      )

      const fP = f.i32()
      const lastOff = f.i32()
      const s0 = f.f64()
      const b1 = f.f64()
      const hEnd = f.i32()
      const t0 = f.i32()
      f.lg(wr).ic(1).op(OP_I32_ADD).ls(fP)
      f.setFo(pKnots, fP, 0, () => f.getFo(pKnots, nP, 0))
      f.ifVoid(
        () =>
          f
            .lg(pClosed)
            .lg(fP)
            .lg(minP)
            .op(OP_I32_GT_S)
            .op(OP_I32_AND)
            .lg(pQuads)
            .lg(fP)
            .ic(1)
            .op(OP_I32_SUB)
            .ic(6)
            .op(OP_I32_MUL)
            .lt(lastOff)
            .lg(zeroOff)
            .lg(pCand)
            .call(fnTryMergePair)
            .ic(0)
            .op(OP_I32_NE)
            .op(OP_I32_AND),
        () => {
          emitToPoly(f, pCand, zeroOff, cPoly, zeroOff)
          f.getFo(pKnots, fP, -1).ls(s0)
          f.lg(pKnots).mem64(OP_F64_LOAD, 8).ls(b1)
          f.fc(1).lg(pRange).lg(s0).op(OP_F64_SUB).lg(b1).op(OP_F64_ADD).op(OP_F64_DIV).ls(inv)
          f.ic(0).ls(hEnd)
          f.forLoop(
            null,
            () => f.lg(hEnd).lg(pULen).op(OP_I32_LT_S),
            () => f.lg(hEnd).ic(1).op(OP_I32_ADD).ls(hEnd),
            () => {
              f.getFo(pU, hEnd, 0).lg(b1).op(OP_F64_GE).brkIf()
            },
          )
          f.lg(pULen).ls(t0)
          f.forLoop(
            null,
            () => f.lg(t0).ic(0).op(OP_I32_GT_S),
            () => f.lg(t0).ic(1).op(OP_I32_SUB).ls(t0),
            () => {
              f.getFo(pU, t0, -1).lg(s0).op(OP_F64_LT).brkIf()
            },
          )
          f.lg(pData)
            .lg(pU)
            .lg(t0)
            .lg(pULen)
            .lg(s0)
            .lg(inv)
            .lg(cPoly)
            .lg(bSq)
            .fc(0)
            .call(fnSpanSliceErrorSq)
            .ls(eSq)
          f.ifVoid(
            () => f.lg(eSq).lg(bSq).op(OP_F64_LE),
            () => {
              f.lg(pData)
                .lg(pU)
                .ic(0)
                .lg(hEnd)
                .lg(s0)
                .lg(pRange)
                .op(OP_F64_SUB)
                .lg(inv)
                .lg(cPoly)
                .lg(bSq)
                .lg(eSq)
                .call(fnSpanSliceErrorSq)
                .ls(eSq)
              f.ifVoid(
                () => f.lg(eSq).lg(bSq).op(OP_F64_LE),
                () => {
                  emitCopyQuad(f, pQuads, zeroOff, pCand, zeroOff)
                  f.lg(fP).ic(1).op(OP_I32_SUB).ls(fP)
                },
              )
            },
          )
        },
      )
      f.lg(fP)
    },
  )

  // fitClosedPolyline(ptsPtr, nPts, tol, fitScratchPtr, dynBase, outPtrCell) -> i32
  // Returns quad float count (divisible by 6), 0 if degenerate, -1 on OOM.
  const fnFitClosedPolyline = defFn(
    [WASM_I32, WASM_I32, WASM_F64, WASM_I32, WASM_I32, WASM_I32],
    [WASM_I32],
    (f) => {
      const [pPts, pNPts, pTol, pFS, pDyn, pOutCell] = [0, 1, 2, 3, 4, 5]
      const lensPtr = f.i32()
      const length = f.f64()
      const i = f.i32()
      const p = f.i32()
      const j = f.i32()
      const dx = f.f64()
      const dy = f.f64()
      const l = f.f64()
      const count = f.i32()
      const sp = f.f64()
      const workPtr = f.i32()
      const turnPtr = f.i32()
      const dBufPtr = f.i32()
      const idxPtr = f.i32()
      const coordsPtr = f.i32()
      const outQuadsPtr = f.i32()
      const spE = f.f64()
      const seg = f.i32()
      const cum = f.f64()
      const k = f.i32()
      const tgt = f.f64()
      const tt = f.f64()
      const s = f.i32()
      const x0 = f.f64()
      const y0 = f.f64()
      const d = f.i32()
      const cCount = f.i32()
      const nFloats = f.i32()

      f.ifVoid(
        () => f.lg(pNPts).ic(3).op(OP_I32_LT_S),
        () => {
          f.ic(0).op(OP_RETURN)
        },
      )
      f.lg(pDyn).ls(lensPtr)
      f.ifVoid(
        () =>
          f
            .lg(lensPtr)
            .lg(pNPts)
            .ic(1)
            .op(OP_I32_ADD)
            .ic(3)
            .op(OP_I32_SHL)
            .op(OP_I32_ADD)
            .call(fnEnsureMem)
            .op(OP_I32_EQZ),
        () => {
          f.ic(-1).op(OP_RETURN)
        },
      )

      f.fc(0).ls(length)
      f.forLoop(
        () => f.ic(0).ls(i).ic(0).ls(p),
        () => f.lg(i).lg(pNPts).op(OP_I32_LT_S),
        () => {
          f.lg(i).ic(1).op(OP_I32_ADD).ls(i)
          f.lg(p).ic(2).op(OP_I32_ADD).ls(p)
        },
        () => {
          f.ifVal(
            WASM_I32,
            () => f.lg(i).ic(1).op(OP_I32_ADD).lg(pNPts).op(OP_I32_LT_S),
            () => f.lg(p).ic(2).op(OP_I32_ADD),
            () => f.ic(0),
          ).ls(j)
          f.getFo(pPts, j, 0).getFo(pPts, p, 0).op(OP_F64_SUB).ls(dx)
          f.getFo(pPts, j, 1).getFo(pPts, p, 1).op(OP_F64_SUB).ls(dy)
          f.ifVal(
            WASM_F64,
            () => f.lg(dx).fc(0).op(OP_F64_EQ),
            () => f.lg(dy).op(OP_F64_ABS),
            () =>
              f.ifVal(
                WASM_F64,
                () => f.lg(dy).fc(0).op(OP_F64_EQ),
                () => f.lg(dx).op(OP_F64_ABS),
                () =>
                  f
                    .lg(dx)
                    .lg(dx)
                    .op(OP_F64_MUL)
                    .lg(dy)
                    .lg(dy)
                    .op(OP_F64_MUL)
                    .op(OP_F64_ADD)
                    .op(OP_F64_SQRT),
              ),
          ).ls(l)
          f.setFo(lensPtr, i, 0, () => f.lg(l))
          f.lg(length).lg(l).op(OP_F64_ADD).ls(length)
        },
      )
      f.ifVoid(
        () => f.lg(length).fc(1e-6).op(OP_F64_GT).op(OP_I32_EQZ),
        () => {
          f.ic(0).op(OP_RETURN)
        },
      )

      f.lg(length)
        .fc(STEP)
        .op(OP_F64_DIV)
        .fc(0.5)
        .op(OP_F64_ADD)
        .op(OP_F64_FLOOR)
        .op(OP_I32_TRUNC_F64_S)
        .ls(count)
      f.ifVoid(
        () => f.lg(count).ic(8).op(OP_I32_LT_S),
        () => f.ic(8).ls(count),
      )
      f.lg(length).lg(count).op(OP_F64_CONVERT_I32_S).op(OP_F64_DIV).ls(sp)

      f.lg(lensPtr).lg(pNPts).ic(1).op(OP_I32_ADD).ic(3).op(OP_I32_SHL).op(OP_I32_ADD).ls(workPtr)
      f.lg(workPtr).lg(count).ic(16).op(OP_I32_MUL).op(OP_I32_ADD).ls(turnPtr)
      f.lg(workPtr).lg(count).ic(24).op(OP_I32_MUL).op(OP_I32_ADD).ls(dBufPtr)
      f.lg(workPtr).lg(count).ic(40).op(OP_I32_MUL).op(OP_I32_ADD).ls(idxPtr)
      f.lg(idxPtr)
        .lg(count)
        .ic(4)
        .op(OP_I32_MUL)
        .op(OP_I32_ADD)
        .ic(7)
        .op(OP_I32_ADD)
        .ic(-8)
        .op(OP_I32_AND)
        .ls(coordsPtr)
      f.lg(coordsPtr).lg(count).ic(16).op(OP_I32_MUL).op(OP_I32_ADD).ls(outQuadsPtr)
      f.ifVoid(
        () => f.lg(outQuadsPtr).call(fnEnsureMem).op(OP_I32_EQZ),
        () => {
          f.ic(-1).op(OP_RETURN)
        },
      )

      // emitRange
      f.lg(length).lg(count).op(OP_F64_CONVERT_I32_S).op(OP_F64_DIV).ls(spE)
      f.ic(0).ls(seg).fc(0).ls(cum)
      f.forLoop(
        () => f.ic(0).ls(k),
        () => f.lg(k).lg(count).op(OP_I32_LT_S),
        () => f.lg(k).ic(1).op(OP_I32_ADD).ls(k),
        () => {
          f.lg(k).op(OP_F64_CONVERT_I32_S).lg(spE).op(OP_F64_MUL).ls(tgt)
          f.forLoop(
            null,
            () => f.lg(seg).lg(pNPts).ic(1).op(OP_I32_SUB).op(OP_I32_LT_S),
            () => {
              f.lg(cum).lg(l).op(OP_F64_ADD).ls(cum)
              f.lg(seg).ic(1).op(OP_I32_ADD).ls(seg)
            },
            () => {
              f.getFo(lensPtr, seg, 0).lt(l).lg(cum).op(OP_F64_ADD).lg(tgt).op(OP_F64_GT).brkIf()
            },
          )
          f.getFo(lensPtr, seg, 0).ls(l)
          f.ifVal(
            WASM_F64,
            () => f.lg(l).fc(0).op(OP_F64_GT),
            () => f.lg(tgt).lg(cum).op(OP_F64_SUB).lg(l).op(OP_F64_DIV),
            () => f.fc(0),
          ).ls(tt)
          f.lg(seg).ic(1).op(OP_I32_SHL).ls(s)
          f.ifVal(
            WASM_I32,
            () => f.lg(seg).ic(1).op(OP_I32_ADD).lg(pNPts).op(OP_I32_LT_S),
            () => f.lg(s).ic(2).op(OP_I32_ADD),
            () => f.ic(0),
          ).ls(j)
          f.getFo(pPts, s, 0).ls(x0)
          f.getFo(pPts, s, 1).ls(y0)
          f.lg(k).ic(1).op(OP_I32_SHL).ls(d)
          f.setFo(workPtr, d, 0, () =>
            f.lg(x0).getFo(pPts, j, 0).lg(x0).op(OP_F64_SUB).lg(tt).op(OP_F64_MUL).op(OP_F64_ADD),
          )
          f.setFo(workPtr, d, 1, () =>
            f.lg(y0).getFo(pPts, j, 1).lg(y0).op(OP_F64_SUB).lg(tt).op(OP_F64_MUL).op(OP_F64_ADD),
          )
        },
      )

      const matPtr = f.i32()
      const rhsPtr = f.i32()
      const ratioPtr = f.i32()
      const errPtr = f.i32()
      const knotsPtr = f.i32()
      const nextKnotsPtr = f.i32()
      const quadsPtr = f.i32()
      const polyPtr = f.i32()
      const candPtr = f.i32()
      const lbPtr = f.i32()
      f.lg(pFS).ic(FS_MAT).op(OP_I32_ADD).ls(matPtr)
      f.lg(pFS).ic(FS_RHS).op(OP_I32_ADD).ls(rhsPtr)
      f.lg(pFS).ic(FS_RATIO).op(OP_I32_ADD).ls(ratioPtr)
      f.lg(pFS).ic(FS_ERR).op(OP_I32_ADD).ls(errPtr)
      f.lg(pFS).ic(FS_KNOTS).op(OP_I32_ADD).ls(knotsPtr)
      f.lg(pFS).ic(FS_NEXT_KNOTS).op(OP_I32_ADD).ls(nextKnotsPtr)
      f.lg(pFS).ic(FS_QUADS).op(OP_I32_ADD).ls(quadsPtr)
      f.lg(pFS).ic(FS_POLY).op(OP_I32_ADD).ls(polyPtr)
      f.lg(pFS).ic(FS_CAND).op(OP_I32_ADD).ls(candPtr)
      f.lg(pFS).ic(FS_LB).op(OP_I32_ADD).ls(lbPtr)

      f.lg(workPtr)
        .lg(count)
        .lg(length)
        .lg(sp)
        .lg(turnPtr)
        .lg(idxPtr)
        .lg(coordsPtr)
        .lg(lbPtr)
        .call(fnFindCorners)
        .ls(cCount)

      const st = f.i32()
      const srcPtr = f.i32()
      const fLen = f.i32()
      const qi = f.i32()
      const fP = f.i32()
      f.ifVoid(
        () => f.lg(cCount).ic(0).op(OP_I32_EQ),
        () => {
          f.ifVal(
            WASM_I32,
            () => f.lg(count).ic(64).op(OP_I32_GT_S),
            () => f.ic(2),
            () => f.ic(1),
          ).ls(st)
          f.ifVoid(
            () => f.lg(st).ic(1).op(OP_I32_GT_S),
            () => {
              f.lg(dBufPtr).ls(srcPtr).ic(0).ls(fLen)
              f.forLoop(
                () => f.ic(0).ls(i).ic(0).ls(d),
                () => f.lg(i).lg(count).op(OP_I32_LT_S),
                () => {
                  f.lg(i).ic(2).op(OP_I32_ADD).ls(i)
                  f.lg(d).ic(2).op(OP_I32_ADD).ls(d)
                },
                () => {
                  f.lg(i).ic(1).op(OP_I32_SHL).ls(qi)
                  f.setFo(dBufPtr, d, 0, () => f.getFo(workPtr, qi, 0))
                  f.setFo(dBufPtr, d, 1, () => f.getFo(workPtr, qi, 1))
                  f.setFo(turnPtr, fLen, 0, () =>
                    f.lg(i).op(OP_F64_CONVERT_I32_S).lg(sp).op(OP_F64_MUL),
                  )
                  f.lg(fLen).ic(1).op(OP_I32_ADD).ls(fLen)
                },
              )
            },
            () => {
              f.lg(workPtr).ls(srcPtr).lg(count).ls(fLen)
              f.forLoop(
                () => f.ic(0).ls(i),
                () => f.lg(i).lg(count).op(OP_I32_LT_S),
                () => f.lg(i).ic(1).op(OP_I32_ADD).ls(i),
                () =>
                  f.setFo(turnPtr, i, 0, () =>
                    f.lg(i).op(OP_F64_CONVERT_I32_S).lg(sp).op(OP_F64_MUL),
                  ),
              )
            },
          )
          f.lg(srcPtr).lg(turnPtr).lg(fLen).lg(length).ic(1).fc(0).fc(0).fc(0).fc(0).lg(pTol)
          f.ifVal(
            WASM_F64,
            () => f.lg(st).ic(1).op(OP_I32_GT_S),
            () => f.fc(1.02),
            () => f.fc(1),
          )
          f.lg(matPtr)
            .lg(rhsPtr)
            .lg(ratioPtr)
            .lg(quadsPtr)
            .lg(polyPtr)
            .lg(errPtr)
            .lg(knotsPtr)
            .lg(nextKnotsPtr)
            .lg(candPtr)
          f.call(fnFitSpan).ls(fP)
          f.lg(fP).ic(6).op(OP_I32_MUL).ls(nFloats)
          f.lg(pOutCell).lg(quadsPtr).mem32(OP_I32_STORE)
          f.lg(quadsPtr).ls(srcPtr)
        },
        () => {
          const trim = f.i32()
          const oLen = f.i32()
          const c = f.i32()
          const fromIdx = f.i32()
          const nextC = f.i32()
          const toIdx = f.i32()
          const steps = f.i32()
          const range = f.f64()
          const sLen = f.i32()
          const fx = f.f64()
          const fy = f.f64()
          const lx = f.f64()
          const ly = f.f64()
          const straight = f.i32()
          const qStart = f.i32()
          const sdx = f.f64()
          const sdy = f.f64()
          const sLSq = f.f64()
          const invLSq = f.f64()
          const tolSq = f.f64()
          const midQ = f.i32()
          const mSq = f.f64()
          const qi0 = f.i32()
          const dSq = f.f64()
          const lastI = f.i32()
          const qIdx = f.i32()
          const nextIdx = f.i32()
          const fqFloats = f.i32()

          f.fc(CORNER_TRIM)
            .lg(sp)
            .op(OP_F64_DIV)
            .fc(0.5)
            .op(OP_F64_ADD)
            .op(OP_F64_FLOOR)
            .op(OP_I32_TRUNC_F64_S)
            .ls(trim)
          f.ifVoid(
            () => f.lg(trim).ic(1).op(OP_I32_LT_S),
            () => f.ic(1).ls(trim),
          )
          f.ic(0).ls(oLen)
          f.lg(pTol).lg(pTol).op(OP_F64_MUL).ls(tolSq)
          f.forLoop(
            () => f.ic(0).ls(c),
            () => f.lg(c).lg(cCount).op(OP_I32_LT_S),
            () => f.lg(c).ic(1).op(OP_I32_ADD).ls(c),
            () => {
              f.getI(idxPtr, () => f.lg(c)).ls(fromIdx)
              f.ifVal(
                WASM_I32,
                () => f.lg(c).ic(1).op(OP_I32_ADD).lg(cCount).op(OP_I32_LT_S),
                () => f.lg(c).ic(1).op(OP_I32_ADD),
                () => f.ic(0),
              ).ls(nextC)
              f.getI(idxPtr, () => f.lg(nextC)).ls(toIdx)
              f.ifVal(
                WASM_I32,
                () => f.lg(cCount).ic(1).op(OP_I32_EQ),
                () => f.lg(count),
                () => f.lg(toIdx).lg(fromIdx).op(OP_I32_SUB).lg(count).call(fnWrap),
              ).ls(steps)
              f.lg(steps).op(OP_F64_CONVERT_I32_S).lg(sp).op(OP_F64_MUL).ls(range)
              f.lg(steps).ic(2).lg(trim).op(OP_I32_MUL).op(OP_I32_SUB).ic(1).op(OP_I32_ADD).ls(sLen)
              f.getF(coordsPtr, () => f.lg(c).ic(1).op(OP_I32_SHL)).ls(fx)
              f.getF(coordsPtr, () => f.lg(c).ic(1).op(OP_I32_SHL).ic(1).op(OP_I32_ADD)).ls(fy)
              f.getF(coordsPtr, () => f.lg(nextC).ic(1).op(OP_I32_SHL)).ls(lx)
              f.getF(coordsPtr, () => f.lg(nextC).ic(1).op(OP_I32_SHL).ic(1).op(OP_I32_ADD)).ls(ly)
              f.lg(sLen).ic(2).op(OP_I32_LT_S).ls(straight)
              f.lg(fromIdx).lg(trim).op(OP_I32_ADD).lg(count).call(fnWrap).ls(qStart)
              f.ifVoid(
                () => f.lg(straight).op(OP_I32_EQZ),
                () => {
                  f.lg(lx).lg(fx).op(OP_F64_SUB).ls(sdx)
                  f.lg(ly).lg(fy).op(OP_F64_SUB).ls(sdy)
                  f.lg(sdx)
                    .lg(sdx)
                    .op(OP_F64_MUL)
                    .lg(sdy)
                    .lg(sdy)
                    .op(OP_F64_MUL)
                    .op(OP_F64_ADD)
                    .ls(sLSq)
                  f.ifVoid(
                    () => f.lg(sLSq).fc(1e-10).op(OP_F64_GT),
                    () => {
                      f.fc(1).lg(sLSq).op(OP_F64_DIV).ls(invLSq)
                      f.lg(qStart)
                        .lg(sLen)
                        .ic(1)
                        .op(OP_I32_SHR_S)
                        .op(OP_I32_ADD)
                        .lg(count)
                        .call(fnWrap)
                        .ic(1)
                        .op(OP_I32_SHL)
                        .ls(midQ)
                      f.getFo(workPtr, midQ, 0)
                        .lg(fx)
                        .op(OP_F64_SUB)
                        .getFo(workPtr, midQ, 1)
                        .lg(fy)
                        .op(OP_F64_SUB)
                        .lg(sdx)
                        .lg(sdy)
                        .lg(invLSq)
                        .call(fnSegDistSq)
                        .ls(mSq)
                      f.ifVoid(
                        () => f.lg(mSq).lg(tolSq).op(OP_F64_LE),
                        () => {
                          f.lg(qStart).ls(qi0)
                          f.forLoop(
                            () => f.ic(0).ls(k),
                            () => f.lg(k).lg(sLen).op(OP_I32_LT_S),
                            () => f.lg(k).ic(1).op(OP_I32_ADD).ls(k),
                            () => {
                              f.lg(qi0).ic(1).op(OP_I32_SHL).ls(qi)
                              f.getFo(workPtr, qi, 0)
                                .lg(fx)
                                .op(OP_F64_SUB)
                                .getFo(workPtr, qi, 1)
                                .lg(fy)
                                .op(OP_F64_SUB)
                                .lg(sdx)
                                .lg(sdy)
                                .lg(invLSq)
                                .call(fnSegDistSq)
                                .ls(dSq)
                              f.ifVoid(
                                () => f.lg(dSq).lg(mSq).op(OP_F64_GT),
                                () => {
                                  f.lg(dSq).ls(mSq)
                                  f.lg(mSq).lg(tolSq).op(OP_F64_GT).brkIf()
                                },
                              )
                              f.lg(qi0).ic(1).op(OP_I32_ADD).ls(qi0)
                              f.ifVoid(
                                () => f.lg(qi0).lg(count).op(OP_I32_EQ),
                                () => f.ic(0).ls(qi0),
                              )
                            },
                          )
                        },
                      )
                      f.ifVoid(
                        () => f.lg(mSq).lg(tolSq).op(OP_F64_LE),
                        () => f.ic(1).ls(straight),
                      )
                    },
                  )
                },
              )
              f.ifVoid(
                () => f.lg(straight),
                () => {
                  f.ifVoid(
                    () =>
                      f
                        .lg(outQuadsPtr)
                        .lg(oLen)
                        .ic(6)
                        .op(OP_I32_ADD)
                        .ic(3)
                        .op(OP_I32_SHL)
                        .op(OP_I32_ADD)
                        .call(fnEnsureMem)
                        .op(OP_I32_EQZ),
                    () => {
                      f.ic(-1).op(OP_RETURN)
                    },
                  )
                  f.setFo(outQuadsPtr, oLen, 0, () => f.lg(fx))
                  f.setFo(outQuadsPtr, oLen, 1, () => f.lg(fy))
                  f.setFo(outQuadsPtr, oLen, 2, () =>
                    f.fc(0.5).lg(fx).lg(lx).op(OP_F64_ADD).op(OP_F64_MUL),
                  )
                  f.setFo(outQuadsPtr, oLen, 3, () =>
                    f.fc(0.5).lg(fy).lg(ly).op(OP_F64_ADD).op(OP_F64_MUL),
                  )
                  f.setFo(outQuadsPtr, oLen, 4, () => f.lg(lx))
                  f.setFo(outQuadsPtr, oLen, 5, () => f.lg(ly))
                  f.lg(oLen).ic(6).op(OP_I32_ADD).ls(oLen)
                  f.cont()
                },
              )
              f.ifVal(
                WASM_I32,
                () => f.lg(sLen).ic(48).op(OP_I32_GT_S),
                () => f.ic(2),
                () => f.ic(1),
              ).ls(st)
              f.lg(sLen).ic(1).op(OP_I32_SUB).ls(lastI)
              f.ic(0).ls(fLen).ic(0).ls(k).ic(0).ls(d).lg(qStart).ls(qIdx)
              f.forLoop(
                null,
                () => f.ic(1),
                null,
                () => {
                  f.lg(qIdx).ic(1).op(OP_I32_SHL).ls(qi)
                  f.setFo(dBufPtr, d, 0, () => f.getFo(workPtr, qi, 0))
                  f.setFo(dBufPtr, d, 1, () => f.getFo(workPtr, qi, 1))
                  f.setFo(turnPtr, fLen, 0, () =>
                    f.lg(trim).lg(k).op(OP_I32_ADD).op(OP_F64_CONVERT_I32_S).lg(sp).op(OP_F64_MUL),
                  )
                  f.lg(fLen).ic(1).op(OP_I32_ADD).ls(fLen)
                  f.lg(k).lg(lastI).op(OP_I32_GE_S).brkIf()
                  f.lg(d).ic(2).op(OP_I32_ADD).ls(d)
                  f.ifVal(
                    WASM_I32,
                    () => f.lg(k).lg(st).op(OP_I32_ADD).lg(lastI).op(OP_I32_GT_S),
                    () => f.lg(lastI),
                    () => f.lg(k).lg(st).op(OP_I32_ADD),
                  ).ls(nextIdx)
                  f.lg(qIdx)
                    .lg(nextIdx)
                    .lg(k)
                    .op(OP_I32_SUB)
                    .op(OP_I32_ADD)
                    .lg(count)
                    .call(fnWrap)
                    .ls(qIdx)
                  f.lg(nextIdx).ls(k)
                },
              )
              f.lg(dBufPtr)
                .lg(turnPtr)
                .lg(fLen)
                .lg(range)
                .ic(0)
                .lg(fx)
                .lg(fy)
                .lg(lx)
                .lg(ly)
                .lg(pTol)
              f.ifVal(
                WASM_F64,
                () => f.lg(st).ic(1).op(OP_I32_GT_S),
                () => f.fc(1.02),
                () => f.fc(1),
              )
              f.lg(matPtr)
                .lg(rhsPtr)
                .lg(ratioPtr)
                .lg(quadsPtr)
                .lg(polyPtr)
                .lg(errPtr)
                .lg(knotsPtr)
                .lg(nextKnotsPtr)
                .lg(candPtr)
              f.call(fnFitSpan).ic(6).op(OP_I32_MUL).ls(fqFloats)
              f.ifVoid(
                () =>
                  f
                    .lg(outQuadsPtr)
                    .lg(oLen)
                    .lg(fqFloats)
                    .op(OP_I32_ADD)
                    .ic(3)
                    .op(OP_I32_SHL)
                    .op(OP_I32_ADD)
                    .call(fnEnsureMem)
                    .op(OP_I32_EQZ),
                () => {
                  f.ic(-1).op(OP_RETURN)
                },
              )
              f.forLoop(
                () => f.ic(0).ls(k),
                () => f.lg(k).lg(fqFloats).op(OP_I32_LT_S),
                () => f.lg(k).ic(1).op(OP_I32_ADD).ls(k),
                () =>
                  f.setF(
                    outQuadsPtr,
                    () => f.lg(oLen).lg(k).op(OP_I32_ADD),
                    () => f.getFo(quadsPtr, k, 0),
                  ),
              )
              f.lg(oLen).lg(fqFloats).op(OP_I32_ADD).ls(oLen)
            },
          )
          f.lg(oLen).ls(nFloats)
          f.lg(pOutCell).lg(outQuadsPtr).mem32(OP_I32_STORE)
          f.lg(outQuadsPtr).ls(srcPtr)
        },
      )

      const prevOff = f.i32()
      f.forLoop(
        () => f.ic(0).ls(i),
        () => f.lg(i).lg(nFloats).op(OP_I32_LT_S),
        () => f.lg(i).ic(6).op(OP_I32_ADD).ls(i),
        () => {
          f.ifVal(
            WASM_I32,
            () => f.lg(i),
            () => f.lg(i),
            () => f.lg(nFloats),
          )
            .ic(6)
            .op(OP_I32_SUB)
            .ls(prevOff)
          f.setFo(srcPtr, i, 0, () => f.getFo(srcPtr, prevOff, 4))
          f.setFo(srcPtr, i, 1, () => f.getFo(srcPtr, prevOff, 5))
        },
      )
      f.lg(nFloats)
    },
  )

  // fittedAreaIfSound(qPtr, lenFloats) -> f64
  const fnFittedAreaIfSound = defFn([WASM_I32, WASM_I32], [WASM_F64], (f) => {
    const [pQ, pLen] = [0, 1]
    const area = f.f64()
    const o = f.i32()
    const x0 = f.f64()
    const y0 = f.f64()
    const cx = f.f64()
    const cy = f.f64()
    const x1 = f.f64()
    const y1 = f.f64()
    const isFiniteF64 = (v: number) => f.lg(v).lg(v).op(OP_F64_SUB).fc(0).op(OP_F64_NE)
    f.ifVoid(
      () => f.lg(pLen).ic(12).op(OP_I32_LT_S),
      () => {
        f.fc(NaN).op(OP_RETURN)
      },
    )
    f.fc(0).ls(area)
    f.forLoop(
      () => f.ic(0).ls(o),
      () => f.lg(o).lg(pLen).op(OP_I32_LT_S),
      () => f.lg(o).ic(6).op(OP_I32_ADD).ls(o),
      () => {
        f.getFo(pQ, o, 0).ls(x0)
        f.getFo(pQ, o, 1).ls(y0)
        f.getFo(pQ, o, 2).ls(cx)
        f.getFo(pQ, o, 3).ls(cy)
        f.getFo(pQ, o, 4).ls(x1)
        f.getFo(pQ, o, 5).ls(y1)
        f.ifVoid(
          () => {
            isFiniteF64(x0)
            isFiniteF64(y0)
            f.op(OP_I32_OR)
            isFiniteF64(cx)
            f.op(OP_I32_OR)
            isFiniteF64(cy)
            f.op(OP_I32_OR)
            isFiniteF64(x1)
            f.op(OP_I32_OR)
            isFiniteF64(y1)
            f.op(OP_I32_OR)
            f.lg(x0)
              .lg(x1)
              .op(OP_F64_SUB)
              .op(OP_F64_ABS)
              .lg(y0)
              .lg(y1)
              .op(OP_F64_SUB)
              .op(OP_F64_ABS)
              .op(OP_F64_ADD)
              .fc(1e-6)
              .op(OP_F64_LT)
            f.op(OP_I32_OR)
          },
          () => {
            f.fc(NaN).op(OP_RETURN)
          },
        )
        f.lg(area)
          .lg(x0)
          .lg(y1)
          .op(OP_F64_MUL)
          .lg(x1)
          .lg(y0)
          .op(OP_F64_MUL)
          .op(OP_F64_SUB)
          .fc(0.5)
          .op(OP_F64_MUL)
          .lg(x0)
          .lg(cx)
          .op(OP_F64_SUB)
          .lg(y1)
          .lg(cy)
          .op(OP_F64_SUB)
          .op(OP_F64_MUL)
          .lg(x1)
          .lg(cx)
          .op(OP_F64_SUB)
          .lg(y0)
          .lg(cy)
          .op(OP_F64_SUB)
          .op(OP_F64_MUL)
          .op(OP_F64_SUB)
          .fc(3)
          .op(OP_F64_DIV)
          .op(OP_F64_SUB)
          .op(OP_F64_ADD)
          .ls(area)
      },
    )
    f.lg(area)
  })

  // fitContours(contourCount, polyPtr, startsPtr, originX, baselineY, tol, workBase, polyLenFloats) -> i32
  const fnFitContours = defFn(
    [WASM_I32, WASM_I32, WASM_I32, WASM_F64, WASM_F64, WASM_F64, WASM_I32, WASM_I32],
    [WASM_I32],
    (f) => {
      const [pCount, pPoly, pStarts, pOx, pBy, pTol, pWork, pPolyLen] = [0, 1, 2, 3, 4, 5, 6, 7]
      const resCap = f.i32()
      const resPtr = f.i32()
      const fsPtr = f.i32()
      const dynBase = f.i32()
      const outCell = f.i32()
      const minX = f.f64()
      const maxX = f.f64()
      const minY = f.f64()
      const maxY = f.f64()
      const at = f.i32()
      const c = f.i32()
      const start = f.i32()
      const end = f.i32()
      const n = f.i32()
      const ptsPtr = f.i32()
      const area = f.f64()
      const i = f.i32()
      const j = f.i32()
      const qLen = f.i32()
      const qPtr = f.i32()
      const fitted = f.f64()
      const o = f.i32()
      const qx0 = f.f64()
      const qy0 = f.f64()
      const qcx = f.f64()
      const qcy = f.f64()
      const qx1 = f.f64()
      const qy1 = f.f64()
      const lo = f.f64()
      const hi = f.f64()
      const d0 = f.f64()
      const den = f.f64()
      const ext = f.f64()
      const dst = f.i32()

      f.lg(pPolyLen).ic(8).op(OP_I32_MUL).ls(resCap)
      f.ifVoid(
        () => f.lg(resCap).ic(4096).op(OP_I32_LT_S),
        () => f.ic(4096).ls(resCap),
      )
      f.lg(pWork).ls(resPtr)
      f.lg(resPtr)
        .lg(resCap)
        .ic(2)
        .op(OP_I32_SHL)
        .ic(7)
        .op(OP_I32_ADD)
        .ic(-8)
        .op(OP_I32_AND)
        .op(OP_I32_ADD)
        .ls(fsPtr)
      f.lg(fsPtr).ic(FS_TOTAL).op(OP_I32_ADD).ls(dynBase)
      f.lg(fsPtr)
        .ic(FS_CAND + 96)
        .op(OP_I32_ADD)
        .ls(outCell)
      f.ifVoid(
        () => f.lg(dynBase).ic(16384).op(OP_I32_ADD).call(fnEnsureMem).op(OP_I32_EQZ),
        () => {
          f.ic(-1).op(OP_RETURN)
        },
      )

      f.fc(Infinity).ls(minX).fc(-Infinity).ls(maxX).fc(Infinity).ls(minY).fc(-Infinity).ls(maxY)
      f.ic(0).ls(at)

      f.forLoop(
        () => f.ic(0).ls(c),
        () => f.lg(c).lg(pCount).op(OP_I32_LT_S),
        () => f.lg(c).ic(1).op(OP_I32_ADD).ls(c),
        () => {
          f.getI(pStarts, () => f.lg(c).ic(1).op(OP_I32_SHL)).ls(start)
          f.getI(pStarts, () => f.lg(c).ic(1).op(OP_I32_SHL).ic(1).op(OP_I32_ADD)).ls(end)
          f.lg(end).lg(start).op(OP_I32_SUB).ls(n)
          f.lg(pPoly).lg(start).ic(3).op(OP_I32_SHL).op(OP_I32_ADD).ls(ptsPtr)
          f.fc(0).ls(area)
          f.forLoop(
            () => f.ic(0).ls(i),
            () => f.lg(i).lg(n).op(OP_I32_LT_S),
            () => f.lg(i).ic(2).op(OP_I32_ADD).ls(i),
            () => {
              f.ifVal(
                WASM_I32,
                () => f.lg(i).ic(2).op(OP_I32_ADD).lg(n).op(OP_I32_LT_S),
                () => f.lg(i).ic(2).op(OP_I32_ADD),
                () => f.ic(0),
              ).ls(j)
              f.lg(area)
                .getFo(ptsPtr, i, 0)
                .getFo(ptsPtr, j, 1)
                .op(OP_F64_MUL)
                .getFo(ptsPtr, j, 0)
                .getFo(ptsPtr, i, 1)
                .op(OP_F64_MUL)
                .op(OP_F64_SUB)
                .op(OP_F64_ADD)
                .ls(area)
            },
          )
          f.lg(area).fc(0.5).op(OP_F64_MUL).ls(area)
          f.lg(ptsPtr)
            .lg(n)
            .ic(1)
            .op(OP_I32_SHR_S)
            .lg(pTol)
            .lg(fsPtr)
            .lg(dynBase)
            .lg(outCell)
            .call(fnFitClosedPolyline)
            .ls(qLen)
          f.ifVoid(
            () => f.lg(qLen).ic(0).op(OP_I32_LT_S),
            () => {
              f.ic(-1).op(OP_RETURN)
            },
          )
          f.lg(outCell).mem32(OP_I32_LOAD).ls(qPtr)
          f.ifVoid(
            () => f.lg(qLen).ic(0).op(OP_I32_GT_S),
            () => {
              f.lg(qPtr).lg(qLen).call(fnFittedAreaIfSound).ls(fitted)
              f.ifVoid(
                () =>
                  f
                    .lg(fitted)
                    .lg(area)
                    .op(OP_F64_MUL)
                    .fc(0)
                    .op(OP_F64_GT)
                    .op(OP_I32_EQZ)
                    .lg(fitted)
                    .op(OP_F64_ABS)
                    .fc(0.25)
                    .lg(area)
                    .op(OP_F64_ABS)
                    .op(OP_F64_MUL)
                    .op(OP_F64_LT)
                    .op(OP_I32_OR),
                () => f.ic(0).ls(qLen),
              )
            },
          )
          f.ifVoid(
            () => f.lg(qLen).ic(0).op(OP_I32_EQ),
            () => {
              f.lg(n).ic(3).op(OP_I32_MUL).ls(qLen)
              f.lg(dynBase).ls(qPtr)
              f.ifVoid(
                () =>
                  f
                    .lg(qPtr)
                    .lg(qLen)
                    .ic(3)
                    .op(OP_I32_SHL)
                    .op(OP_I32_ADD)
                    .call(fnEnsureMem)
                    .op(OP_I32_EQZ),
                () => {
                  f.ic(-1).op(OP_RETURN)
                },
              )
              f.forLoop(
                () => f.ic(0).ls(i).ic(0).ls(o),
                () => f.lg(i).lg(n).op(OP_I32_LT_S),
                () => {
                  f.lg(i).ic(2).op(OP_I32_ADD).ls(i)
                  f.lg(o).ic(6).op(OP_I32_ADD).ls(o)
                },
                () => {
                  f.ifVal(
                    WASM_I32,
                    () => f.lg(i).ic(2).op(OP_I32_ADD).lg(n).op(OP_I32_LT_S),
                    () => f.lg(i).ic(2).op(OP_I32_ADD),
                    () => f.ic(0),
                  ).ls(j)
                  f.setFo(qPtr, o, 0, () => f.getFo(ptsPtr, i, 0))
                  f.setFo(qPtr, o, 1, () => f.getFo(ptsPtr, i, 1))
                  f.setFo(qPtr, o, 2, () =>
                    f.getFo(ptsPtr, i, 0).getFo(ptsPtr, j, 0).op(OP_F64_ADD).fc(0.5).op(OP_F64_MUL),
                  )
                  f.setFo(qPtr, o, 3, () =>
                    f.getFo(ptsPtr, i, 1).getFo(ptsPtr, j, 1).op(OP_F64_ADD).fc(0.5).op(OP_F64_MUL),
                  )
                  f.setFo(qPtr, o, 4, () => f.getFo(ptsPtr, j, 0))
                  f.setFo(qPtr, o, 5, () => f.getFo(ptsPtr, j, 1))
                },
              )
              f.lg(qPtr).lg(qLen).call(fnFittedAreaIfSound).ls(fitted)
              f.lg(fitted).lg(fitted).op(OP_F64_NE).contIf()
            },
          )
          f.ifVoid(
            () => f.lg(at).lg(qLen).op(OP_I32_ADD).lg(resCap).op(OP_I32_GT_S),
            () => {
              f.ic(-1).op(OP_RETURN)
            },
          )

          const boundAxis = (v0: number, vc: number, v1: number, mn: number, mx: number) => {
            f.ifVal(
              WASM_F64,
              () => f.lg(v0).lg(v1).op(OP_F64_LT),
              () => f.lg(v0),
              () => f.lg(v1),
            ).ls(lo)
            f.ifVal(
              WASM_F64,
              () => f.lg(v0).lg(v1).op(OP_F64_LT),
              () => f.lg(v1),
              () => f.lg(v0),
            ).ls(hi)
            f.ifVoid(
              () => f.lg(vc).lg(lo).op(OP_F64_LT).lg(vc).lg(hi).op(OP_F64_GT).op(OP_I32_OR),
              () => {
                f.lg(v0).lg(vc).op(OP_F64_SUB).ls(d0)
                f.lg(d0).lg(v1).lg(vc).op(OP_F64_SUB).op(OP_F64_ADD).ls(den)
                f.ifVoid(
                  () => f.lg(den).fc(0).op(OP_F64_NE),
                  () => {
                    f.lg(v0)
                      .lg(d0)
                      .lg(d0)
                      .op(OP_F64_MUL)
                      .lg(den)
                      .op(OP_F64_DIV)
                      .op(OP_F64_SUB)
                      .ls(ext)
                    f.ifVoid(
                      () => f.lg(ext).lg(lo).op(OP_F64_LT),
                      () => f.lg(ext).ls(lo),
                    )
                    f.ifVoid(
                      () => f.lg(ext).lg(hi).op(OP_F64_GT),
                      () => f.lg(ext).ls(hi),
                    )
                  },
                )
              },
            )
            f.ifVoid(
              () => f.lg(lo).lg(mn).op(OP_F64_LT),
              () => f.lg(lo).ls(mn),
            )
            f.ifVoid(
              () => f.lg(hi).lg(mx).op(OP_F64_GT),
              () => f.lg(hi).ls(mx),
            )
          }

          f.forLoop(
            () => f.ic(0).ls(o),
            () => f.lg(o).lg(qLen).op(OP_I32_LT_S),
            () => {
              f.lg(o).ic(6).op(OP_I32_ADD).ls(o)
              f.lg(at).ic(6).op(OP_I32_ADD).ls(at)
            },
            () => {
              f.getFo(qPtr, o, 0).lg(pOx).op(OP_F64_SUB).ls(qx0)
              f.lg(pBy).getFo(qPtr, o, 1).op(OP_F64_SUB).ls(qy0)
              f.getFo(qPtr, o, 2).lg(pOx).op(OP_F64_SUB).ls(qcx)
              f.lg(pBy).getFo(qPtr, o, 3).op(OP_F64_SUB).ls(qcy)
              f.getFo(qPtr, o, 4).lg(pOx).op(OP_F64_SUB).ls(qx1)
              f.lg(pBy).getFo(qPtr, o, 5).op(OP_F64_SUB).ls(qy1)
              f.lg(resPtr).lg(at).ic(2).op(OP_I32_SHL).op(OP_I32_ADD).ls(dst)
              f.lg(dst).lg(qx0).op(OP_F32_DEMOTE_F64).mem32(OP_F32_STORE, 0)
              f.lg(dst).lg(qy0).op(OP_F32_DEMOTE_F64).mem32(OP_F32_STORE, 4)
              f.lg(dst).lg(qcx).op(OP_F32_DEMOTE_F64).mem32(OP_F32_STORE, 8)
              f.lg(dst).lg(qcy).op(OP_F32_DEMOTE_F64).mem32(OP_F32_STORE, 12)
              f.lg(dst).lg(qx1).op(OP_F32_DEMOTE_F64).mem32(OP_F32_STORE, 16)
              f.lg(dst).lg(qy1).op(OP_F32_DEMOTE_F64).mem32(OP_F32_STORE, 20)
              boundAxis(qx0, qcx, qx1, minX, maxX)
              boundAxis(qy0, qcy, qy1, minY, maxY)
            },
          )
        },
      )

      f.ic(0).lg(resPtr).mem32(OP_I32_STORE, OFF_META_RES_PTR)
      f.ifVoid(
        () => f.lg(at).ic(0).op(OP_I32_GT_S),
        () => {
          f.ic(0).lg(minX).mem64(OP_F64_STORE, OFF_META_BBOX)
          f.ic(0)
            .lg(minY)
            .mem64(OP_F64_STORE, OFF_META_BBOX + 8)
          f.ic(0)
            .lg(maxX)
            .mem64(OP_F64_STORE, OFF_META_BBOX + 16)
          f.ic(0)
            .lg(maxY)
            .mem64(OP_F64_STORE, OFF_META_BBOX + 24)
        },
        () => {
          for (let b = 0; b < 32; b += 8)
            f.ic(0)
              .fc(0)
              .mem64(OP_F64_STORE, OFF_META_BBOX + b)
        },
      )
      f.lg(at)
    },
  )

  // traceAndFit(tilePtr, w, h, rowStride, scratchPtr, cleanNextBytes, originX, baselineY, tol) -> i32
  const fnTraceAndFit = defFn(
    [WASM_I32, WASM_I32, WASM_I32, WASM_I32, WASM_I32, WASM_I32, WASM_F64, WASM_F64, WASM_F64],
    [WASM_I32],
    (f) => {
      const [_pTile, _pW, _pH, _pStride, pScratch, _pClean, pOx, pBy, pTol] = [
        0, 1, 2, 3, 4, 5, 6, 7, 8,
      ]
      const count = f.i32()
      const polyLen = f.i32()
      const startsPtr = f.i32()
      const polyPtr = f.i32()
      const workBase = f.i32()
      for (let a = 0; a < 6; a++) f.lg(a)
      f.call(msFuncIdx).ls(count)
      f.ifVoid(
        () => f.lg(count).ic(0).op(OP_I32_LE_S),
        () => {
          f.ic(0).lg(pScratch).mem32(OP_I32_STORE, OFF_META_RES_PTR)
          for (let b = 0; b < 32; b += 8)
            f.ic(0)
              .fc(0)
              .mem64(OP_F64_STORE, OFF_META_BBOX + b)
          f.ic(0).op(OP_RETURN)
        },
      )
      f.ic(0).mem32(OP_I32_LOAD, OFF_META_POLY_LEN).ls(polyLen)
      f.ic(0).mem32(OP_I32_LOAD, OFF_META_STARTS_PTR).ls(startsPtr)
      f.ic(0).mem32(OP_I32_LOAD, OFF_META_POLY_PTR).ls(polyPtr)
      f.lg(polyPtr)
        .lg(polyLen)
        .ic(3)
        .op(OP_I32_SHL)
        .op(OP_I32_ADD)
        .ic(7)
        .op(OP_I32_ADD)
        .ic(-8)
        .op(OP_I32_AND)
        .ls(workBase)
      f.lg(count)
        .lg(polyPtr)
        .lg(startsPtr)
        .lg(pOx)
        .lg(pBy)
        .lg(pTol)
        .lg(workBase)
        .lg(polyLen)
        .call(fnFitContours)
    },
  )

  return {
    types,
    funcTypeIndices,
    bodies,
    exports: [['tf', fnTraceAndFit]],
  }
}
