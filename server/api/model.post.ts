import { defineEventHandler, readMultipartFormData, createError } from "h3"
import { promises as fs } from "fs"
import path from "path"

// Persist TensorFlow.js model artifacts to a local folder under project root.
const dir = path.resolve(process.cwd(), ".data/model")

export default defineEventHandler(async (event) => {
  // Accept multipart/form-data: files model.json, weights.bin; optional agent.json
  const form = await readMultipartFormData(event)
  if (!form) throw createError({ statusCode: 400, statusMessage: "No form data" })

  await fs.mkdir(dir, { recursive: true })

  const byName: Record<string, Buffer> = {}
  for (const part of form) {
    if (!part.name) continue
    // Normalize to Buffer
    const data = (part as { data?: unknown }).data
    let buf: Buffer | null = null
    if (data instanceof Uint8Array) buf = Buffer.from(data)
    else if (typeof data === "string") buf = Buffer.from(data)
    else if (data != null) {
      try {
        buf = Buffer.from(String(data))
      } catch {
        buf = null
      }
    }
    if (buf) byName[part.name] = buf
  }

  if (!byName["model.json"] || !byName["weights.bin"]) {
    throw createError({ statusCode: 400, statusMessage: "Missing model.json or weights.bin" })
  }

  await fs.writeFile(path.join(dir, "model.json"), byName["model.json"])
  await fs.writeFile(path.join(dir, "weights.bin"), byName["weights.bin"])

  if (byName["agent.json"]) {
    await fs.writeFile(path.join(dir, "agent.json"), byName["agent.json"])
  }

  return { ok: true }
})
