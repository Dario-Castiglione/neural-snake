import { defineEventHandler } from "h3"

export default defineEventHandler(() => ({ ok: true, message: "server alive" }))
