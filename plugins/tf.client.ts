import * as tf from "@tensorflow/tfjs"
import "@tensorflow/tfjs-backend-webgl"
import { defineNuxtPlugin } from "nuxt/app"

export default defineNuxtPlugin(async () => {
  try {
    if (tf.getBackend() !== "webgl") {
      await tf.setBackend("webgl")
    }
    await tf.ready()
    console.log("[tf] ready · backend =", tf.getBackend())
  } catch (e) {
    console.warn("[tf] init error", e)
  }
  return { provide: { tf } }
})
