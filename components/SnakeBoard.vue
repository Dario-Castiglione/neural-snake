<template>
  <div class="flex flex-col gap-4 p-4 text-white">
    <div class="flex items-center justify-between">
      <span class="text-xs opacity-70">Backend: {{ backend }}</span>
    </div>

    <div class="grid md:grid-cols-[480px_1fr] gap-4 items-start">
      <div>
        <canvas
          ref="canvas"
          :width="size"
          :height="size"
          class="rounded-xl border border-white/10 shadow bg-black/70"
        />

        <div class="flex flex-wrap gap-2 mt-3">
          <button class="px-3 py-1 rounded bg-emerald-500 text-black font-semibold" @click="toggle">
            {{ running ? "Pausa" : "Start" }}
          </button>
          <button class="px-3 py-1 rounded bg-white/10" @click="resetAll">Reset Ep.</button>
          <button class="px-3 py-1 rounded bg-white/10" @click="save">Salva</button>
          <button class="px-3 py-1 rounded bg-white/10" @click="load">Carica</button>
          <button class="px-3 py-1 rounded bg-indigo-500 text-black font-semibold" @click="showStats = true">
            Statistiche
          </button>
          <label class="text-sm ml-2 flex items-center gap-2">
            Velocità
            <input v-model.number="hz" type="range" min="2" max="100" /> {{ hz }} Hz
          </label>
          <label class="text-sm ml-2 flex items-center gap-2">
            Train ogni
            <input
              v-model.number="trainEvery"
              type="number"
              class="w-16 bg-transparent border border-white/20 px-1 rounded"
            />
            step
          </label>
          <label class="text-sm ml-2 flex items-center gap-2 select-none">
            <input v-model="autoSaveEnabled" type="checkbox" class="accent-emerald-500" />
            Auto-save
          </label>
        </div>

        <div class="text-sm opacity-80 mt-1">
          Ep: {{ stats.episodes }} | Steps: {{ stats.steps }} | ε: {{ stats.epsilon.toFixed(2) }} | Loss:
          <span v-if="isFinite(stats.lastLoss)">{{ stats.lastLoss.toFixed(4) }}</span>
          <span v-else>—</span>
          <span v-if="isFinite(meanLoss)"> (media: {{ meanLoss.toFixed(4) }})</span>
          | Replay: {{ stats.replay }} | Score ep: {{ render.score }}
        </div>
      </div>

      <div class="rounded-xl border border-white/10 p-3 max-h-[420px] overflow-auto bg-white/5">
        <div class="font-semibold mb-2">Log</div>
        <div class="space-y-1 text-xs/5">
          <div v-for="(l, i) in logs" :key="i">
            <span class="opacity-60">[{{ l.ts }}]</span>
            <span class="ml-1">{{ l.msg }}</span>
          </div>
        </div>
        <div class="mt-2 flex gap-2">
          <button class="px-3 py-1 rounded bg-white/10" @click="logs = []">Pulisci log</button>
        </div>
      </div>
    </div>
  </div>
  <StatsModal
    v-model="showStats"
    :stats="stats"
    :train-losses="trainLosses"
    :episode-scores="episodeScores"
    :episode-rewards="episodeRewards"
    :episode-lens="episodeLens"
    :greedy-window="greedyWindow"
  />
</template>

<script setup lang="ts">
  import { useSnakeEnv } from "../composables/useSnakeEnv"
  import WorkerUrl from "../workers/brain.worker.ts?worker&url"
  import StatsModal from "./StatsModal.vue"

  const size = 480
  let grid = 8
  const cell = size / grid

  const mode = ref<"reduced" | "full">("reduced")
  const hz = ref(0)
  const trainEvery = ref(0)
  const running = ref(false)
  const backend = ref("…")
  type LogEntry = { ts: string; msg: string }
  const logs = ref<LogEntry[]>([])

  const showStats = ref(false)
  const trainLosses = ref<number[]>([])
  const episodeScores = ref<number[]>([])
  const episodeRewards = ref<number[]>([])
  const episodeLens = ref<number[]>([])
  const epLosses = ref<number[]>([])
  const epRewards = ref<number[]>([])
  const epStepCounter = ref(0)
  const greedyWindow = ref<number[]>([])

  // Stats sparkline rendering moved into StatsModal component

  let env = useSnakeEnv(grid)
  let { getStateSize, reset, step, getState, getRender } = env

  const stats = ref({
    steps: 0,
    episodes: 0,
    epsilon: 1,
    lastLoss: NaN as number,
    replay: 0,
    lr: undefined as number | undefined,
  })
  const canvas = ref<HTMLCanvasElement | null>(null)
  let raf: number | null = null
  let acc = 0
  let lastT = 0
  const render = ref(getRender())

  let reqId = 0
  const pending = new Map<number, (v: unknown) => void>()
  let worker: Worker | null = null
  let agentReady = false
  let workerReady = false
  const agentStateSize = ref(0)
  // Auto-save configuration and state
  let autoSaveEvery = 1000
  const lastAutoSaveStep = ref(0)
  const autoSaving = ref(false)
  const autoSaveEnabled = ref(true)

  function setupWorker() {
    try {
      worker = new Worker(WorkerUrl as string, { type: "module" })
    } catch (e) {
      appendLog("❌ Worker init fallita: " + String(e))
      return
    }
    workerReady = true
    type MessageData =
      | { type: "backend"; backend: string; rid?: number }
      | { type: "inited"; rid?: number }
      | { type: "error"; error: unknown; rid?: number }
      | { type: "train"; loss: number; rid?: number }
      | {
          type: "stats"
          steps: number
          episodes: number
          epsilon: number
          lastLoss: number
          replay: number
          lr?: number
          rid?: number
        }
      | { type: string; [k: string]: unknown }

    worker.addEventListener("message", (ev) => {
      try {
        const data: MessageData = (ev.data ?? {}) as MessageData
        const rid = (data as { rid?: number }).rid
        const type = data.type
        if (type === "backend") {
          const b = (data as { backend: string }).backend
          if (typeof b === "string") {
            backend.value = b
            appendLog(`🧠 TF backend: <b>${b}</b>`)
          }
        }
        if (type === "inited") {
          agentReady = true
          appendLog("✅ Agent pronto")
        }
        if (type === "error") appendLog("❌ " + String((data as { error: unknown }).error))
        if (type === "train") {
          // Accumula le loss per episodio
          const loss = Number((data as { loss: number }).loss)
          if (isFinite(loss)) epLosses.value.push(loss)
          if (isFinite(loss)) {
            trainLosses.value.push(loss)
            // mantieni solo gli ultimi 1000 punti
            if (trainLosses.value.length > 1000) trainLosses.value.splice(0, trainLosses.value.length - 1000)
          }
        }
        if (type === "stats") {
          stats.value = {
            steps: Number((data as { steps: number }).steps) || 0,
            episodes: Number((data as { episodes: number }).episodes) || 0,
            epsilon: Number((data as { epsilon: number }).epsilon) || 0,
            lastLoss: Number((data as { lastLoss: number }).lastLoss),
            replay: Number((data as { replay: number }).replay) || 0,
            lr: typeof (data as { lr?: number }).lr === "number" ? (data as { lr?: number }).lr : undefined,
          }
        }
        if (rid && pending.has(rid)) {
          pending.get(rid)!(ev.data)
          pending.delete(rid)
        }
      } catch (err) {
        appendLog("❌ worker msg: " + String(err))
      }
    })
  }

  function ask<Req extends Record<string, unknown>, Res = unknown>(msg: Req): Promise<Res> {
    return new Promise<Res>((resolve, reject) => {
      if (!worker) return reject(new Error("worker non inizializzato"))
      const rid = ++reqId
      pending.set(rid, (v) => resolve(v as Res))
      worker.postMessage({ ...(msg as object), rid })
      setTimeout(() => {
        if (pending.has(rid)) {
          pending.delete(rid)
          reject(new Error("RPC timeout"))
        }
      }, 8000)
    })
  }

  const meanLoss = computed<number>(() => {
    const arr = trainLosses.value.filter((v) => isFinite(v))
    if (arr.length === 0) return NaN
    return arr.reduce((a, b) => a + b, 0) / arr.length
  })
  // Modal-related sparkline helpers were moved to StatsModal.vue

  function pauseLoop() {
    running.value = false
    if (raf) {
      cancelAnimationFrame(raf)
      raf = null
    }
  }

  function appendLog(s: string) {
    const ts = new Date().toLocaleTimeString()
    logs.value.push({ ts, msg: s })
    if (logs.value.length > 300) logs.value.shift()
    // Auto-pause on errors
    if (s.includes("❌")) {
      pauseLoop()
    }
  }

  let lastAgentOpts: Record<string, unknown> | null = null
  async function initAgent(customOpts?: Record<string, unknown>) {
    try {
      const ss = getStateSize()
      agentStateSize.value = ss
      const res = await ask({
        type: "init",
        stateSize: ss,
        actionSize: 3,
        opts: {
          ...(customOpts || {}),
        },
      })
      if ((res as { type: string }).type === "inited") {
        agentReady = true
        appendLog(`✅ Agent pronto (stateSize=${ss})`)
        if (customOpts) lastAgentOpts = customOpts
      } else appendLog("⚠️ init: risposta inattesa")
    } catch (e) {
      appendLog("❌ init agent: " + String(e))
    }
  }

  function draw() {
    const ctx = canvas.value?.getContext("2d")
    if (!ctx) return
    ctx.clearRect(0, 0, size, size)
    ctx.fillStyle = "#0b0f14"
    ctx.fillRect(0, 0, size, size)
    ctx.strokeStyle = "rgba(255,255,255,.06)"
    for (let i = 0; i <= grid; i++) {
      ctx.beginPath()
      ctx.moveTo(i * cell, 0)
      ctx.lineTo(i * cell, size)
      ctx.stroke()
      ctx.beginPath()
      ctx.moveTo(0, i * cell)
      ctx.lineTo(size, i * cell)
      ctx.stroke()
    }
    ctx.fillStyle = "#e11d48"
    ctx.fillRect(render.value.food.x * cell, render.value.food.y * cell, cell, cell)
    ctx.fillStyle = "#22c55e"
    render.value.snake.forEach((c, idx) => {
      const pad = idx === 0 ? 2 : 4
      ctx.fillRect(c.x * cell + pad, c.y * cell + pad, cell - 2 * pad, cell - 2 * pad)
    })
    if (render.value.done) {
      ctx.fillStyle = "rgba(0,0,0,0.5)"
      ctx.fillRect(0, 0, size, size)
    }
  }

  async function tick(dt: number) {
    acc += dt
    const stepMs = 1000 / hz.value
    while (acc >= stepMs) {
      acc -= stepMs
      if (!agentReady) break
      const s = getState()
      if (s.length !== agentStateSize.value) {
        appendLog(`⏸ Dimensione stato ${s.length}≠${agentStateSize.value}. Attendo re-init…`)
        agentReady = false
        await initAgent()
        break
      }
      let a: 0 | 1 | 2
      try {
        const acted = await ask<
          { type: "act"; state: number[] },
          { type: "act"; action: number; epsilon: number; greedy?: boolean }
        >({
          type: "act",
          state: Array.from(s),
        })
        a = acted.action as 0 | 1 | 2
        if (typeof (acted as { greedy?: boolean }).greedy === "boolean") {
          greedyWindow.value.push((acted as { greedy?: boolean }).greedy ? 1 : 0)
          if (greedyWindow.value.length > 1000) greedyWindow.value.shift()
        }
      } catch (e) {
        appendLog("❌ act: " + String(e))
        break
      }

      const { state: s2, reward, done } = step(a)
      render.value = getRender()
      epStepCounter.value++

      try {
        await ask({ type: "remember", s: Array.from(s), a, r: reward, s2: Array.from(s2), done })
        // Accumula reward per episodio
        epRewards.value.push(reward)
      } catch (e) {
        appendLog("❌ remember: " + String(e))
      }

      if (stats.value.steps % trainEvery.value === 0) {
        try {
          await ask<{ type: "train"; batches: number }, { type: "train"; loss: number; trained: number }>({
            type: "train",
            batches: 1,
          })
        } catch (e) {
          appendLog("❌ train: " + String(e))
        }
      }

      try {
        const st = await ask<
          { type: "stats" },
          {
            type: "stats"
            steps: number
            episodes: number
            epsilon: number
            lastLoss: number
            replay: number
            lr?: number
          }
        >({ type: "stats" })
        stats.value = {
          steps: st.steps,
          episodes: st.episodes,
          epsilon: st.epsilon,
          lastLoss: st.lastLoss,
          replay: st.replay,
          lr: st.lr,
        }
        // Trigger auto-save every N steps in background
        const milestone = Math.floor(stats.value.steps / autoSaveEvery) * autoSaveEvery
        if (autoSaveEnabled.value && !autoSaving.value && milestone > lastAutoSaveStep.value && milestone > 0) {
          autoSaving.value = true
          ;(async () => {
            appendLog(`💾 Auto-save @ ${milestone} steps…`)
            try {
              await save()
              lastAutoSaveStep.value = milestone
              appendLog("✅ Auto-save completato")
            } catch (e) {
              appendLog("⚠️ auto-save fallito: " + String(e))
            } finally {
              autoSaving.value = false
            }
          })()
        }
      } catch (e) {
        appendLog("❌ stats: " + String(e))
      }

      if (done) {
        // Calcola la media delle loss per episodio
        let epLossMsg = ""
        if (epLosses.value.length > 0) {
          const valid = epLosses.value.filter((v: number) => isFinite(v))
          if (valid.length > 0) {
            const mean = valid.reduce((a: number, b: number) => a + b, 0) / valid.length
            epLossMsg = ` | 📉 mean loss ep: ${mean.toFixed(4)}`
          }
        }
        // Calcola il reward totale dell'episodio
        const totalReward = epRewards.value.reduce((a: number, b: number) => a + b, 0)
        episodeScores.value.push(render.value.score)
        episodeRewards.value.push(totalReward)
        episodeLens.value.push(epStepCounter.value)
        epStepCounter.value = 0
        // mantieni solo gli ultimi 500 episodi per i grafici
        if (episodeScores.value.length > 500) episodeScores.value.splice(0, episodeScores.value.length - 500)
        if (episodeRewards.value.length > 500) episodeRewards.value.splice(0, episodeRewards.value.length - 500)
        const rewardMsg = ` | 🏅 reward ep: ${totalReward.toFixed(2)}`
        appendLog(`🏁 Ep #${stats.value.episodes} · score=${render.value.score}${epLossMsg}${rewardMsg}`)
        epLosses.value = []
        epRewards.value = []
        reset()
      }

      draw()
    }
    if (running.value) {
      raf = requestAnimationFrame(loop)
    }
  }

  function loop(t: number) {
    const dt = lastT === 0 ? 16 : t - lastT
    lastT = t
    tick(dt)
  }

  function toggle() {
    if (!workerReady) appendLog("⏳ Worker non ancora pronto…")
    running.value = !running.value
    if (running.value) {
      lastT = 0
      acc = 0
      raf = requestAnimationFrame(loop)
    } else if (raf) {
      cancelAnimationFrame(raf)
      raf = null
    }
  }

  async function resetAll() {
    reset()
    try {
      await ask({ type: "reset" })
    } catch {
      /* ignore */
    }
  }
  async function save() {
    try {
      // Retry a few times if the worker reports it's busy (e.g., during training)
      let attempts = 0
      let res: { type: string; ok: boolean; error?: string } | null = null
      while (attempts < 3) {
        attempts++
        res = (await ask<{ type: "save" }, { type: "save"; ok: boolean; error?: string }>({ type: "save" })) as {
          type: string
          ok: boolean
          error?: string
        }
        if (res.ok || !(res.error || "").includes("busy")) break
        // small backoff before retry
        await new Promise((r) => setTimeout(r, 150))
      }
      if (!res) throw new Error("no response")
      if ((res as { ok: boolean }).ok) {
        // Persistenza lato server
        try {
          const snap = await ask<{ type: "export" }, { type: "export"; state: unknown }>({ type: "export" })
          // Salva snapshot solo lato server
          try {
            await fetch("/api/agent", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ state: snap.state }),
            })
          } catch {
            /* ignore remote agent save failure */
          }
          appendLog("🧠 Snapshot agente salvato")
        } catch (e) {
          appendLog("⚠️ impossibile salvare lo snapshot agente: " + String(e))
        }
        appendLog("✅ Modello e stato agente salvati sul server")
      } else {
        const e = (res as { error?: string }).error
        appendLog("❌ save failed" + (e ? ": " + e : ""))
      }
    } catch (e) {
      appendLog("❌ save: " + String(e))
    }
  }

  async function load() {
    try {
      const res = await ask<{ type: "load" }, { type: "load"; ok: boolean; error?: string }>({ type: "load" })
      if ((res as { ok: boolean }).ok) {
        appendLog("✅ Modello e stato agente caricati dal server")
        // Aggiorna immediatamente le statistiche in UI dopo il load
        try {
          const st = await ask<
            { type: "stats" },
            {
              type: "stats"
              steps: number
              episodes: number
              epsilon: number
              lastLoss: number
              replay: number
              lr?: number
            }
          >({ type: "stats" })
          stats.value = {
            steps: st.steps,
            episodes: st.episodes,
            epsilon: st.epsilon,
            lastLoss: st.lastLoss,
            replay: st.replay,
            lr: st.lr,
          }
        } catch (e) {
          appendLog("⚠️ refresh stats post-load fallito: " + String(e))
        }
      } else {
        appendLog("❌ load failed: " + (res as { error?: string }).error)
      }
    } catch (e) {
      appendLog("❌ load: " + String(e))
    }
  }

  watch(mode, async (m) => {
    running.value = false
    if (raf) {
      cancelAnimationFrame(raf)
      raf = null
    }
    setMode(m)
    appendLog("🔁 Cambio stato → reset & re-init (mode=" + m + ")")
    try {
      await ask({ type: "reset" })
    } catch {
      /* ignore */
    }
    agentReady = false
    await initAgent(lastAgentOpts ?? undefined)
  })

  onMounted(async () => {
    draw()
    setupWorker()
    try {
      const resp = await fetch("/config.json", { cache: "no-store" })
      if (resp.ok) {
        const cfg = await resp.json()
        // Apply UI/game params
        if (typeof cfg.hz === "number") hz.value = cfg.hz
        if (typeof cfg.trainEvery === "number") trainEvery.value = cfg.trainEvery
        if (typeof cfg.autoSaveEvery === "number") autoSaveEvery = cfg.autoSaveEvery
        // If grid changed, recreate env and rewire helpers
        if (typeof cfg.grid === "number" && cfg.grid > 2 && cfg.grid !== grid) {
          grid = cfg.grid
          env = useSnakeEnv(grid, cfg.env)
          ;({ getStateSize, reset, step, getState, getRender } = env)
          render.value = getRender()
        }
        // If env opts provided without grid change, still recreate env to apply shaping
        if (cfg.env && (!env || typeof cfg.grid !== "number" || cfg.grid === grid)) {
          env = useSnakeEnv(grid, cfg.env)
          ;({ getStateSize, reset, step, getState, getRender } = env)
          render.value = getRender()
        }
        // Init agent with agent opts from config
        lastAgentOpts = cfg.agent || null
        await initAgent(lastAgentOpts || undefined)
      } else {
        appendLog("❌ config.json non trovato: impossibile inizializzare l'agente")
      }
    } catch {
      appendLog("❌ errore nel caricamento di config.json: impossibile inizializzare l'agente")
    }
    setTimeout(() => {
      if (!agentReady) appendLog('⚠️ Agent non ancora pronto: controlla build del worker (type: "module").')
    }, 3000)
  })

  // caricamento lato server

  onBeforeUnmount(() => {
    if (raf) cancelAnimationFrame(raf)
    worker?.terminate()
  })

  // Stub per gestione modalità (estendibile in futuro)
  function setMode(_m: "reduced" | "full") {}
</script>

<style scoped>
  input[type="range"] {
    vertical-align: middle;
  }
</style>
