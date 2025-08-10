// Minimal Snake environment for RL.
// - Grid-based board with wrap-around borders (no wall death)
// - Fixed-length snake (length 1) to keep planning horizon short
// - Rewards: +10 on food, small per-step penalty; optional distance shaping
// - Episode ends if too many steps pass without eating (stall)
export type Dir = "U" | "R" | "D" | "L"
export type Cell = { x: number; y: number }

export function useSnakeEnv(
  grid = 12,
  opts?: {
    distanceShaping?: boolean
    distanceCoeff?: number
    seed?: number
    stallLimit?: number
    stepPenalty?: number
  }
) {
  let snake: Cell[] = []
  let dir: Dir = "R"
  let food: Cell = { x: 0, y: 0 }
  let done = false
  let score = 0
  let sinceFood = 0
  // Simplicity-first knobs (validated via config.schema.json)
  const STALL = Math.max(1, Math.floor(opts?.stallLimit ?? 100))
  const STEP_PEN = Math.max(0, opts?.stepPenalty ?? 0.005)
  // Seeded RNG (Mulberry32) for reproducible food placement
  let rngState = (opts?.seed ?? 0) >>> 0 || 0x9e3779b9
  function rand() {
    rngState = (rngState + 0x6d2b79f5) >>> 0
    let t = rngState
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }

  function reset() {
    const m = Math.floor(grid / 2)
    // Fixed-length snake: single-cell at center
    snake = [{ x: m, y: m }]
    dir = "R"
    food = spawnFood()
    done = false
    score = 0
    sinceFood = 0
  }

  // Uniform food spawn avoiding the current snake cell
  function spawnFood(): Cell {
    const occ = new Set(snake.map((c) => `${c.x},${c.y}`))
    while (true) {
      const x = Math.floor(rand() * grid)
      const y = Math.floor(rand() * grid)
      if (!occ.has(`${x},${y}`)) return { x, y }
    }
  }

  function dirVec(d: Dir) {
    return d === "U"
      ? { dx: 0, dy: -1 }
      : d === "R"
      ? { dx: 1, dy: 0 }
      : d === "D"
      ? { dx: 0, dy: 1 }
      : { dx: -1, dy: 0 }
  }
  function leftOf(d: Dir): Dir {
    return d === "U" ? "L" : d === "L" ? "D" : d === "D" ? "R" : "U"
  }
  function rightOf(d: Dir): Dir {
    return d === "U" ? "R" : d === "R" ? "D" : d === "D" ? "L" : "U"
  }
  // Move one cell in current direction with wrap-around
  function forward(h: Cell, d: Dir) {
    const { dx, dy } = dirVec(d)
    // Wrap around borders for simplicity
    const nx = (h.x + dx + grid) % grid
    const ny = (h.y + dy + grid) % grid
    return { x: nx, y: ny }
  }
  // No collisions in minimal mode (wrap + fixed length)
  function hit(_c: Cell) {
    // Retained for interface completeness
    return false
  }

  function step(a: 0 | 1 | 2) {
    if (done) return { state: getState(), reward: 0, done, score }
    if (snake.length === 0) {
      reset()
    }
    if (a === 1) dir = leftOf(dir)
    else if (a === 2) dir = rightOf(dir)

    const head = snake[0]
    if (!head) {
      reset()
    }
    const n = forward(snake[0]!, dir)
    if (hit(n)) {
      done = true
      const r = -10 // penalità più forte per la morte
      return { state: getState(), reward: r, done, score }
    }

    const h0 = snake[0] || n
    const prevDist = Math.abs(food.x - h0.x) + Math.abs(food.y - h0.y)
    // Apply action: move head forward and compute reward
    snake.unshift(n)
    let r = 0
    r -= STEP_PEN
    if (n.x === food.x && n.y === food.y) {
      score++
      r += 10
      food = spawnFood()
      sinceFood = 0
    } else {
      sinceFood++
    }
    // Fixed-length snake: always remove tail
    snake.pop()
    if (opts?.distanceShaping) {
      const newDist = Math.abs(food.x - n.x) + Math.abs(food.y - n.y)
      const coeff = typeof opts.distanceCoeff === "number" ? opts.distanceCoeff : 0.01
      r += coeff * (prevDist - newDist)
    }

    if (sinceFood >= STALL) {
      done = true
      r -= 3 // simple stall penalty
    }
    return { state: getState(), reward: r, done, score }
  }

  function getState() {
    const N = grid * grid
    const S = new Float32Array(3 * N + 6)
    const h = snake[0]
    if (h) {
      S[h.y * grid + h.x] = 1
      for (let i = 1; i < snake.length; i++) {
        const b = snake[i]
        if (b) S[N + b.y * grid + b.x] = 1
      }
    }
    S[2 * N + food.y * grid + food.x] = 1
    const base = 3 * N
    S[base + 0] = dir === "U" ? 1 : 0
    S[base + 1] = dir === "R" ? 1 : 0
    S[base + 2] = dir === "D" ? 1 : 0
    S[base + 3] = dir === "L" ? 1 : 0
    const to = h ? { x: food.x - h.x, y: food.y - h.y } : { x: 0, y: 0 }
    const max = grid - 1
    S[base + 4] = to.x / max
    S[base + 5] = to.y / max
    return S
  }

  const getStateSize = () => 3 * grid * grid + 6
  const getRender = () => ({ grid, snake: [...snake], food: { ...food }, score, done })

  reset()

  return { grid, getStateSize, getState, step, reset, getRender }
}
