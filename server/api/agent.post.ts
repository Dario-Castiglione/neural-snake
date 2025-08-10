import { defineEventHandler, readBody } from "h3"
import { promises as fs } from "fs"
import path from "path"

// Persist lightweight agent snapshot (counters etc.) alongside model.
const dir = path.resolve(process.cwd(), ".data/model")

export default defineEventHandler(async (event) => {
  const body = await readBody<{ state: unknown }>(event)
  if (!body || typeof body !== "object") return { ok: false, error: "invalid body" }
  await fs.mkdir(dir, { recursive: true })
  await fs.writeFile(path.join(dir, "agent.json"), JSON.stringify(body.state ?? null))
  return { ok: true }
})
