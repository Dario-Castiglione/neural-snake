import * as tf from "@tensorflow/tfjs"
import "@tensorflow/tfjs-backend-webgl"
import "@tensorflow/tfjs-backend-webgpu"
import { defineNuxtPlugin } from "nuxt/app"

export default defineNuxtPlugin(async () => {
  try {
    // Prefer WebGPU if available; probe a tiny op; fallback to WebGL if it fails
    async function probe(): Promise<boolean> {
      try {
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
    console.log("[tf] ready · backend =", tf.getBackend())
  } catch (e) {
    console.warn("[tf] init error", e)
  }
  return { provide: { tf } }
})
