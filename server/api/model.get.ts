import { defineEventHandler } from "h3"
import { promises as fs } from "fs"
import path from "path"

// Read TensorFlow.js model artifacts from the local folder.
const dir = path.resolve(process.cwd(), ".data/model")

export default defineEventHandler(async () => {
  // Small, local deployment: return JSON+base64; in production you'd stream or sign URLs.
  try {
    const [model, weights, agent] = await Promise.all([
      fs.readFile(path.join(dir, "model.json")),
      fs.readFile(path.join(dir, "weights.bin")),
      fs.readFile(path.join(dir, "agent.json")).catch(() => Buffer.from("")),
    ])
    return {
      ok: true,
      model: model.toString("utf-8"),
      weights: weights.toString("base64"),
      agent: agent.length ? agent.toString("utf-8") : null,
    }
  } catch {
    return { ok: false, error: "Not found" }
  }
})
