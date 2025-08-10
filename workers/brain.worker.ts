/// <reference lib="webworker" />
// Minimal DQN agent running inside a dedicated Web Worker.
// - Uniform replay sampling
// - Single online network and a target network
// - Hard sync every `targetSyncEvery` steps; optional soft update with `tau`
// - Fixed learning rate; mean squared error loss
// The worker exposes a small RPC API consumed by the UI.
import * as tf from "@tensorflow/tfjs"
import "@tensorflow/tfjs-backend-webgl"
import "@tensorflow/tfjs-backend-webgpu"

/**
 * Minimal agent options required by the worker. Keep this type small and stable
 * so the UI and config.json remain easy to maintain.
 */
type AgentOpts = {
  gamma: number
  lr: number
  batchSize: number
  replaySize: number
  startEps: number
  endEps: number
  epsDecaySteps: number
  targetSyncEvery: number
  hidden1: number
  hidden2: number
  minReplayBeforeTrain?: number
  l2?: number
  rewardClip?: number
  /** Optional soft target update factor per training batch (0 disables) */
  tau?: number
}
// Simple seeded PRNG (Mulberry32)
// Use Math.random for simplicity

type AgentSnapshot = {
  steps: number
  episodes: number
  epsilon: number
  lastLoss: number
}

class ReplayBuffer {
  // Very small, uniform replay buffer implementation suitable for browser
  // environments. Sampling is without replacement per batch.
  private s: Float32Array[]
  private a: Int16Array
  private r: Float32Array
  private s2: Float32Array[]
  private d: Uint8Array
  private cap: number
  private idx = 0
  private len = 0
  constructor(capacity: number) {
    this.cap = capacity
    this.s = new Array(capacity)
    this.a = new Int16Array(capacity)
    this.r = new Float32Array(capacity)
    this.s2 = new Array(capacity)
    this.d = new Uint8Array(capacity)
  }
  push(s: Float32Array, a: number, r: number, s2: Float32Array, done: boolean) {
    this.s[this.idx] = new Float32Array(s)
    this.a[this.idx] = a
    this.r[this.idx] = r
    this.s2[this.idx] = new Float32Array(s2)
    this.d[this.idx] = done ? 1 : 0
    this.idx = (this.idx + 1) % this.cap
    this.len = Math.min(this.len + 1, this.cap)
  }
  size() {
    return this.len
  }
  sample(batch: number) {
    const n = Math.min(batch, this.len)
    const idxs: number[] = []
    const seen = new Set<number>()
    while (idxs.length < n) {
      const i = (Math.random() * this.len) | 0
      if (!seen.has(i)) {
        seen.add(i)
        idxs.push(i)
      }
    }
    return {
      idxs,
      s: idxs.map((i) => this.s[i]),
      a: idxs.map((i) => this.a[i]),
      r: idxs.map((i) => this.r[i]),
      s2: idxs.map((i) => this.s2[i]),
      d: idxs.map((i) => this.d[i]),
    }
  }
}

class DQNAgent {
  // Persist-only counters to export/import lightweight agent state
  toJSON() {
    return {
      steps: this.steps,
      episodes: this.episodes,
      epsilon: this.eps,
      lastLoss: this.lastLoss,
    }
  }
  restoreCounters(s: Partial<{ steps: number; episodes: number; epsilon: number; lastLoss: number }>) {
    if (typeof s.steps === "number") this.steps = s.steps
    if (typeof s.episodes === "number") this.episodes = s.episodes
    if (typeof s.epsilon === "number") this.eps = s.epsilon
    if (typeof s.lastLoss === "number") this.lastLoss = s.lastLoss
  }

  fromJSON(data: AgentSnapshot) {
    // Lightweight restore: counters only (safer, avoids replay inconsistencies)
    if (!data) return
    if (typeof data.steps === "number") this.steps = data.steps
    if (typeof data.episodes === "number") this.episodes = data.episodes
    if (typeof data.epsilon === "number") this.eps = data.epsilon
    if (typeof data.lastLoss === "number") this.lastLoss = data.lastLoss
  }
  private model!: tf.LayersModel
  private target!: tf.Sequential
  private opt!: tf.Optimizer
  private rb: ReplayBuffer
  private steps = 0
  private episodes = 0
  private eps: number
  private lastLoss = NaN
  private isTraining = false
  private lastOptLr = 0

  constructor(private stateSize: number, private actionSize: number, private opts: AgentOpts) {
    this.rb = new ReplayBuffer(opts.replaySize)
    this.eps = opts.startEps
    this.build()
  }

  private build() {
    const reg = this.opts.l2 && this.opts.l2 > 0 ? tf.regularizers.l2({ l2: this.opts.l2 }) : undefined
    {
      // Online network
      const m = tf.sequential()
      m.add(
        tf.layers.dense({
          inputShape: [this.stateSize],
          units: this.opts.hidden1,
          activation: "relu",
          kernelRegularizer: reg,
        })
      )
      m.add(tf.layers.dense({ units: this.opts.hidden2, activation: "relu", kernelRegularizer: reg }))
      m.add(tf.layers.dense({ units: this.actionSize, activation: "linear", kernelRegularizer: reg }))
      this.model = m
      // Target network (same shape)
      this.target = tf.sequential()
      this.target.add(
        tf.layers.dense({
          inputShape: [this.stateSize],
          units: this.opts.hidden1,
          activation: "relu",
          kernelRegularizer: reg,
        })
      )
      this.target.add(tf.layers.dense({ units: this.opts.hidden2, activation: "relu", kernelRegularizer: reg }))
      this.target.add(tf.layers.dense({ units: this.actionSize, activation: "linear", kernelRegularizer: reg }))
    }

    this.syncTarget()

    this.opt = tf.train.adam(this.opts.lr)
    this.lastOptLr = this.opts.lr
    this.model.compile({ optimizer: this.opt, loss: "meanSquaredError" })
  }

  private syncTarget(tau = 1) {
    if (tau >= 1) {
      // Hard update: copy model weights into target
      const ws = this.model.getWeights()
      this.target.setWeights(ws)
      // IMPORTANT: do NOT dispose ws; they may reference live Variables
      return
    }
    if (tau <= 0) return
    // Soft update: blend each weight tensor and assign to target
    const ws = this.model.getWeights()
    const tws = this.target.getWeights()
    const oneMinusTau = tf.scalar(1 - tau)
    const tauT = tf.scalar(tau)
    const blended = ws.map((w, i) => tws[i].mul(oneMinusTau).add(w.mul(tauT)))
    this.target.setWeights(blended)
    // Dispose temporaries; do not dispose ws/tws (they can be tied to Variables)
    oneMinusTau.dispose()
    tauT.dispose()
    blended.forEach((t) => t.dispose())
  }

  // No LR schedule; keep fixed optimizer

  private updateEps() {
    const t = Math.min(1, this.steps / this.opts.epsDecaySteps)
    this.eps = this.opts.startEps + (this.opts.endEps - this.opts.startEps) * t
  }

  async act(stateArr: Float32Array) {
    this.updateEps()
    if (Math.random() < this.eps)
      return { action: Math.floor(Math.random() * this.actionSize), epsilon: this.eps, greedy: false }
    const { idxTensor } = tf.tidy(() => {
      const s = tf.tensor2d(stateArr as unknown as number[], [1, this.stateSize])
      const q = this.model.predict(s) as tf.Tensor
      const idxTensor = q.argMax(1)
      return { idxTensor }
    }) as { idxTensor: tf.Tensor }
    const idx = await idxTensor.data()
    idxTensor.dispose()
    return { action: idx[0] as number, epsilon: this.eps, greedy: true }
  }

  remember(s: Float32Array, a: number, r: number, s2: Float32Array, done: boolean) {
    if (this.opts.rewardClip && this.opts.rewardClip > 0)
      r = Math.max(-this.opts.rewardClip, Math.min(this.opts.rewardClip, r))
    this.rb.push(new Float32Array(s), a, r, new Float32Array(s2), !!done)
    this.steps++
    if (done) this.episodes++
    if (this.steps % this.opts.targetSyncEvery === 0) this.syncTarget(1)
  }

  async train(batches = 1) {
    if (this.isTraining) {
      // Evita sovrapposizioni di fit() su WebGL
      return { loss: this.lastLoss, trained: 0 }
    }
    const minSize = Math.max(this.opts.batchSize, this.opts.minReplayBeforeTrain ?? 0)
    if (this.rb.size() < minSize) return { loss: this.lastLoss, trained: 0 }
    this.isTraining = true

    let totalLoss = 0,
      trained = 0
    try {
      for (let i = 0; i < batches; i++) {
        const sample = this.rb.sample(this.opts.batchSize)
        const { s, a, r, s2, d } = sample as unknown as {
          s: Float32Array[]
          a: number[]
          r: number[]
          s2: Float32Array[]
          d: number[]
        }
        const bs = s.length
        const STATE = this.stateSize
        // Build batch tensors
        const S = tf.tensor2d(
          s.flatMap((x) => Array.from(x)),
          [bs, STATE]
        )
        const A = tf.tensor1d(a, "int32")
        const R = tf.tensor1d(r, "float32")
        const S2 = tf.tensor2d(
          s2.flatMap((x) => Array.from(x)),
          [bs, STATE]
        )
        const D = tf.tensor1d(d, "float32")

        // Compute targets y inside a tidy to auto-dispose intermediates
        const y = tf.tidy(() => {
          const QnextAll = this.target.predict(S2) as tf.Tensor
          const QnextMax = (QnextAll as tf.Tensor).max(1)
          const gammaT = tf.scalar(this.opts.gamma)
          const oneT = tf.scalar(1)
          const yOut = R.add(QnextMax.mul(gammaT).mul(oneT.sub(D)))
          // QnextAll, QnextMax, gammaT, oneT get disposed on tidy exit; yOut is kept
          return yOut
        })

        // Build supervised target matrix Y by replacing the chosen action with y
        const QpredAll = this.model.predict(S) as tf.Tensor
        const Y = tf.tidy(() => {
          const Qa = QpredAll as tf.Tensor
          const mask = tf.oneHot(A, this.actionSize).asType("float32")
          const yExp = y.expandDims(1).mul(mask)
          const keep = tf.scalar(1).sub(mask)
          const kept = Qa.mul(keep)
          const Yfinal = kept.add(yExp)
          tf.dispose([mask, yExp, keep, kept])
          return Yfinal
        })

        // One-step gradient update
        const hist = await this.model.trainOnBatch(S, Y)
        const lossVal = Array.isArray(hist) ? Number(hist[0] as number) : Number(hist as number)
        if (isFinite(lossVal)) {
          totalLoss += lossVal
          trained++
          this.lastLoss = lossVal
        }

        // Optional soft update of target network each batch
        if (this.opts.tau && this.opts.tau > 0) this.syncTarget(this.opts.tau)

        tf.dispose([S, A, R, S2, D, y, QpredAll, Y])
      }
      return { loss: totalLoss / Math.max(1, trained), trained }
    } finally {
      this.isTraining = false
    }
  }

  stats() {
    return {
      steps: this.steps,
      episodes: this.episodes,
      epsilon: this.eps,
      lastLoss: this.lastLoss,
      replay: this.rb.size(),
      lr: this.opts.lr,
    }
  }

  async save() {
    // Prevent overlap with training or other saves
    if (this.isTraining) {
      // If a training step is currently running, skip save now
      return { ok: false, error: "busy (training)" }
    }
    this.isTraining = true
    try {
      await tf.ready()
      // Give the backend a moment to flush pending ops
      try {
        await tf.nextFrame()
      } catch {
        /* noop */
      }
      const saveResult = await this.model.save({
        async save(modelArtifacts) {
          const modelJSON = new Blob(
            [
              JSON.stringify({
                modelTopology: modelArtifacts.modelTopology,
                weightSpecs: modelArtifacts.weightSpecs,
              }),
            ],
            { type: "application/json" }
          )
          const weightsBin = new Blob([modelArtifacts.weightData as ArrayBuffer], { type: "application/octet-stream" })
          const form = new FormData()
          form.append("model.json", modelJSON, "model.json")
          form.append("weights.bin", weightsBin, "weights.bin")
          // Use root-relative URL to same-origin API to avoid worker origin pitfalls
          const resp = await fetch("/api/model", { method: "POST", body: form })
          if (!resp.ok) {
            let reason = ""
            try {
              reason = await resp.text()
            } catch {
              /* ignore */
            }
            throw new Error("HTTP " + resp.status + (reason ? ": " + reason : ""))
          }
          return {
            modelArtifactsInfo: {
              dateSaved: new Date(),
              modelTopologyType: "JSON",
              modelTopologyBytes: (modelArtifacts.modelTopology as string | ArrayBuffer)?.toString().length || 0,
              weightSpecsBytes: JSON.stringify(modelArtifacts.weightSpecs).length,
              weightDataBytes: (modelArtifacts.weightData as ArrayBuffer).byteLength,
            },
          } as tf.io.SaveResult
        },
      } as unknown as tf.io.IOHandler)
      void saveResult
      return { ok: true }
    } catch (e: unknown) {
      const msg = (() => {
        if (e && typeof e === "object") {
          const anyE = e as { stack?: unknown; message?: unknown }
          return String(anyE.stack ?? anyE.message ?? e)
        }
        return String(e)
      })()
      return { ok: false, error: msg }
    } finally {
      this.isTraining = false
    }
  }
  async load() {
    try {
      const res = await fetch("/api/model")
      if (!res.ok) throw new Error("HTTP " + res.status)
      const payload = await res.json()
      if (!(payload.ok && payload.model && payload.weights)) throw new Error("payload not found")
      const modelJSON = JSON.parse(payload.model) as {
        modelTopology: unknown
        weightSpecs: tf.io.WeightsManifestEntry[]
      }
      const weightsBin = Uint8Array.from(atob(payload.weights), (c) => c.charCodeAt(0)).buffer
      const handler: tf.io.IOHandler = {
        async load() {
          return {
            modelTopology: modelJSON.modelTopology as tf.io.ModelArtifacts["modelTopology"],
            weightSpecs: modelJSON.weightSpecs as tf.io.WeightsManifestEntry[],
            weightData: weightsBin as ArrayBuffer,
          } as tf.io.ModelArtifacts
        },
      }
      const loaded = await tf.loadLayersModel(handler)
      this.model.setWeights(loaded.getWeights())
      loaded.dispose()
      this.syncTarget()
      if (payload.agent) {
        try {
          const snap = JSON.parse(payload.agent)
          this.fromJSON(snap)
          // Be explicit in restoring counters
          this.restoreCounters({
            steps: Number(snap.steps),
            episodes: Number(snap.episodes),
            epsilon: Number(snap.epsilon),
            lastLoss: Number(snap.lastLoss),
          })
        } catch {
          // ignore snapshot parse errors
        }
      }
      // Ensure training flag is reset
      this.isTraining = false as boolean
      return { ok: true }
    } catch (e) {
      return { ok: false, error: String(e) }
    }
  }

  reset() {
    this.rb = new ReplayBuffer(this.opts.replaySize)
    this.steps = 0
    this.episodes = 0
    this.eps = this.opts.startEps
    this.lastLoss = NaN
  }
}

// —— Worker bootstrap ——
const ctx = self as unknown as DedicatedWorkerGlobalScope
const backendReady = (async () => {
  // Try WebGPU first; probe with a tiny op to catch broken implementations, else fall back to WebGL
  async function probe(): Promise<boolean> {
    try {
      // simple matmul and readback
      const a = tf.ones([2, 2])
      const b = tf.ones([2, 2])
      const c = a.matMul(b)
      await c.data()
      a.dispose()
      b.dispose()
      c.dispose()
      return true
    } catch {
      return false
    }
  }

  let backend = "" as string
  try {
    let ok = false
    try {
      ok = await tf.setBackend("webgpu")
    } catch {
      // ignore
    }
    await tf.ready()
    if (ok) {
      const healthy = await probe()
      if (!healthy) ok = false
    }
    if (!ok) {
      try {
        await tf.setBackend("webgl")
      } catch {
        // ignore
      }
      await tf.ready()
    }
    backend = tf.getBackend()
  } catch {
    // fallback to default backend
    await tf.ready()
    backend = tf.getBackend()
  }
  ctx.postMessage({ type: "backend", backend })
})()

let agent: DQNAgent | null = null

self.onmessage = async (ev: MessageEvent) => {
  const msg = ev.data || {}
  const rid = msg.rid
  try {
    // Ensure backend is initialized before handling any requests (prevents race on init)
    await backendReady
    if (msg.type === "init") {
      const opts = { ...(msg.opts || {}) } as AgentOpts
      // Minimal required fields check to fail fast if JSON is incomplete
      const required: (keyof AgentOpts)[] = [
        "gamma",
        "lr",
        "batchSize",
        "replaySize",
        "startEps",
        "endEps",
        "epsDecaySteps",
        "targetSyncEvery",
        "hidden1",
        "hidden2",
      ]
      for (const k of required) {
        if (!(k in opts)) {
          ctx.postMessage({ rid, type: "error", error: `missing agent option: ${k}` })
          return
        }
      }
      agent = new DQNAgent(msg.stateSize, msg.actionSize, opts)
      ctx.postMessage({
        rid,
        type: "inited",
        ok: true,
        // echo back nothing that overrides config; only signal readiness
      })
      return
    }
    if (!agent) {
      ctx.postMessage({ rid, type: "error", error: "Agent not initialized" })
      return
    }

    if (msg.type === "act") {
      const { action, epsilon, greedy } = await agent.act(toF32(msg.state))
      ctx.postMessage({ rid, type: "act", action, epsilon, greedy })
    } else if (msg.type === "remember") {
      agent.remember(toF32(msg.s), msg.a, msg.r, toF32(msg.s2), msg.done)
      ctx.postMessage({ rid, type: "remember", ok: true })
    } else if (msg.type === "train") {
      const { loss, trained } = await agent.train(msg.batches ?? 1)
      ctx.postMessage({ rid, type: "train", loss, trained })
    } else if (msg.type === "save") {
      const res = await agent.save()
      ctx.postMessage({ rid, type: "save", ...res })
    } else if (msg.type === "load") {
      const res = await agent.load()
      ctx.postMessage({ rid, type: "load", ...res })
    } else if (msg.type === "reset") {
      agent.reset()
      ctx.postMessage({ rid, type: "reset", ok: true })
    } else if (msg.type === "stats") {
      ctx.postMessage({ rid, type: "stats", ...agent.stats() })
    } else if (msg.type === "export") {
      ctx.postMessage({ rid, type: "export", state: agent.toJSON() })
    } else if (msg.type === "import") {
      try {
        agent.fromJSON(msg.state)
        ctx.postMessage({ rid, type: "import", ok: true })
      } catch (e) {
        ctx.postMessage({ rid, type: "import", ok: false, error: String(e) })
      }
    } else if (msg.type === "restore") {
      try {
        const s = msg.stats || {}
        agent.restoreCounters(s)
        ctx.postMessage({ rid, type: "restored", ok: true })
      } catch (e) {
        ctx.postMessage({ rid, type: "restored", ok: false, error: String(e) })
      }
    }
  } catch (e) {
    ctx.postMessage({ rid, type: "error", error: String(e) })
  }
}

function toF32(a: number[] | Float32Array) {
  return a instanceof Float32Array ? a : new Float32Array(a)
}
