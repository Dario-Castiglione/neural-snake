<template>
  <div v-if="modelValue" class="fixed inset-0 z-50 flex items-center justify-center">
    <div class="absolute inset-0 bg-black/60" @click="close" />
    <div
      class="relative z-10 w-[720px] max-w-[95vw] max-h-[85vh] overflow-auto rounded-xl border border-white/10 bg-zinc-900 p-4 shadow-xl"
    >
      <div class="flex items-center justify-between mb-3">
        <h3 class="font-semibold">Apprendimento & Statistiche agente</h3>
        <button class="px-2 py-1 rounded bg-white/10 text-sm" @click="close">Chiudi</button>
      </div>

      <div class="grid md:grid-cols-2 gap-4">
        <div>
          <div class="text-sm opacity-80 mb-1">Loss (training step)</div>
          <svg :width="sparkW" :height="sparkH" class="w-full h-auto bg-white/5 rounded">
            <polyline v-if="lossPath" :points="lossPath" fill="none" stroke="currentColor" stroke-width="1.5" />
            <polyline
              v-if="lossMAPath"
              :points="lossMAPath"
              fill="none"
              stroke="#22c55e"
              stroke-opacity="0.8"
              stroke-width="1.5"
            />
          </svg>
          <div class="text-xs mt-1 opacity-70">
            Ultimi {{ trainLosses.length }} passi · Loss media:
            <span v-if="isFinite(meanLoss)">{{ meanLoss.toFixed(4) }}</span
            ><span v-else>—</span> · MA(50): <span v-if="isFinite(meanLossMA)">{{ meanLossMA.toFixed(4) }}</span
            ><span v-else>—</span>
          </div>
        </div>

        <div>
          <div class="text-sm opacity-80 mb-1">Score per episodio</div>
          <svg :width="sparkW" :height="sparkH" class="w-full h-auto bg-white/5 rounded">
            <polyline v-if="scorePath" :points="scorePath" fill="none" stroke="currentColor" stroke-width="1.5" />
          </svg>
          <div class="text-xs mt-1 opacity-70">Episodi: {{ episodeScores.length }}</div>
        </div>

        <div>
          <div class="text-sm opacity-80 mb-1">Reward totale per episodio</div>
          <svg :width="sparkW" :height="sparkH" class="w-full h-auto bg-white/5 rounded">
            <polyline v-if="rewardPath" :points="rewardPath" fill="none" stroke="currentColor" stroke-width="1.5" />
            <polyline
              v-if="rewardMAPath"
              :points="rewardMAPath"
              fill="none"
              stroke="#22c55e"
              stroke-opacity="0.8"
              stroke-width="1.5"
            />
          </svg>
          <div class="text-xs mt-1 opacity-70">
            Media reward:
            <span v-if="episodeRewards.length">{{
              (episodeRewards.reduce((a, b) => a + b, 0) / episodeRewards.length).toFixed(2)
            }}</span
            ><span v-else>—</span>
            · MA(20):
            <span v-if="episodeRewards.length">{{ rewardMAValue.toFixed(2) }}</span
            ><span v-else>—</span>
          </div>
        </div>

        <div class="text-sm space-y-1">
          <div>
            Steps totali: <b>{{ stats.steps }}</b>
          </div>
          <div>
            Episodi: <b>{{ stats.episodes }}</b>
          </div>
          <div>
            ε (epsilon): <b>{{ stats.epsilon.toFixed(3) }}</b>
          </div>
          <div>
            Replay buffer: <b>{{ stats.replay }}</b>
          </div>
          <div>
            LR attuale: <b>{{ stats.lr ? Number(stats.lr).toExponential(2) : "—" }}</b>
          </div>
          <div>
            Loss ultimo batch: <b v-if="isFinite(stats.lastLoss)">{{ stats.lastLoss.toFixed(4) }}</b
            ><b v-else>—</b>
          </div>
          <div>
            Lunghezza episodio (ultimo): <b v-if="episodeLens.length">{{ episodeLens[episodeLens.length - 1] }}</b
            ><b v-else>—</b>
          </div>
          <div>
            Miglior score: <b>{{ episodeScores.length ? Math.max(...episodeScores) : 0 }}</b>
          </div>
          <div>
            Miglior reward: <b>{{ episodeRewards.length ? Math.max(...episodeRewards).toFixed(2) : 0 }}</b>
          </div>
          <div>
            Greedy rate (ultimi 1000 step):
            <b
              >{{
                greedyWindow.length
                  ? ((100 * greedyWindow.reduce((a, b) => a + b, 0)) / greedyWindow.length).toFixed(1)
                  : "—"
              }}%</b
            >
          </div>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
  import { computed } from "vue"
  // Reusable stats modal. Keeps UI identical to the inline version in SnakeBoard.vue.
  const props = defineProps<{
    modelValue: boolean
    stats: { steps: number; episodes: number; epsilon: number; lastLoss: number; replay: number; lr?: number }
    trainLosses: number[]
    episodeScores: number[]
    episodeRewards: number[]
    episodeLens: number[]
    greedyWindow: number[]
  }>()
  const emit = defineEmits<{ (e: "update:modelValue", v: boolean): void }>()

  function close() {
    emit("update:modelValue", false)
  }

  const sparkW = 340
  const sparkH = 80

  function toPolylinePoints(values: number[], w: number, h: number): string {
    if (!values || values.length === 0) return ""
    const min = Math.min(...values)
    const max = Math.max(...values)
    const span = max - min || 1
    const n = values.length
    const dx = n > 1 ? w / (n - 1) : 0
    const points: string[] = []
    for (let i = 0; i < n; i++) {
      const x = Math.round(i * dx)
      const vi = values[i] ?? 0
      const yNorm = (vi - min) / span
      const y = Math.round(h - yNorm * h)
      points.push(`${x},${y}`)
    }
    return points.join(" ")
  }

  function movingAverage(values: number[], k: number): number[] {
    if (!values || values.length === 0) return []
    if (k <= 1) return [...values]
    const out: number[] = []
    let sum = 0
    for (let i = 0; i < values.length; i++) {
      sum += values[i] ?? 0
      if (i >= k) sum -= values[i - k] ?? 0
      out.push(i >= k - 1 ? sum / k : values[i] ?? 0)
    }
    return out
  }

  const lossPath = computed(() => toPolylinePoints(props.trainLosses, sparkW, sparkH))
  const lossMAPath = computed(() => toPolylinePoints(movingAverage(props.trainLosses, 50), sparkW, sparkH))
  const scorePath = computed(() => toPolylinePoints(props.episodeScores, sparkW, sparkH))
  const rewardPath = computed(() => toPolylinePoints(props.episodeRewards, sparkW, sparkH))
  const rewardMA = computed(() => movingAverage(props.episodeRewards, 20))
  const rewardMAPath = computed(() => toPolylinePoints(rewardMA.value, sparkW, sparkH))
  const rewardMAValue = computed(() => {
    const arr = rewardMA.value
    const v = arr.length ? (arr[arr.length - 1] as number) : NaN
    return Number.isFinite(v) ? v : NaN
  })
  const meanLoss = computed<number>(() => {
    const arr = props.trainLosses.filter((v) => isFinite(v))
    if (arr.length === 0) return NaN
    return arr.reduce((a, b) => a + b, 0) / arr.length
  })
  const meanLossMA = computed<number>(() => {
    const k = 50
    const arr = props.trainLosses.slice(-k).filter((v) => isFinite(v))
    if (arr.length === 0) return NaN
    return arr.reduce((a, b) => a + b, 0) / arr.length
  })
</script>
