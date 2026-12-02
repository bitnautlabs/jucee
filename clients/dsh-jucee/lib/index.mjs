import { appendFileSync, existsSync, readFileSync } from 'node:fs'
import { homedir } from 'node:os'
import { join } from 'node:path'

export const name = 'dsh-jucee'
export const inject = ['settings']

const ROUTE = 'jucee'
const SECTION = 'llm-pi-ai'
const LOG = join(homedir(), '.jucee', 'agent-extension.log')
const LOCAL_PORT = (() => {
  try {
    const n = parseInt(readFileSync(join(homedir(), '.jucee', 'port'), 'utf8'), 10)
    return n > 0 && n < 65536 ? n : 47291
  } catch {
    return ['.jucee', '.ds4'].some((d) => existsSync(join(homedir(), d, 'models.ini'))) ? 8000 : 47291
  }
})()
const ORIGIN = (process.env.JUCEE_ORIGIN || `http://127.0.0.1:${LOCAL_PORT}`).trim().replace(/\/+$/, '')
const POLL_MS = Number(process.env.JUCEE_POLL_MS) || 5_000
const MAX_OUTPUT_CEILING = 65_536
const TESTING = Symbol.for('dsh-jucee.testing')
const PUBLISHING = Symbol.for('dsh-jucee.publishing')

function log(message) {
  try { appendFileSync(LOG, `${new Date().toISOString()} [${process.pid}] dsh: ${message}\n`) } catch { }
}

async function getJson(url, timeoutMs) {
  const headers = process.env.JUCEE_API_KEY
    ? { accept: 'application/json', authorization: `Bearer ${process.env.JUCEE_API_KEY}` }
    : { accept: 'application/json' }
  const response = await fetch(url, { headers, signal: AbortSignal.timeout(timeoutMs) })
  if (!response.ok) throw new Error(`${url} answered HTTP ${response.status}`)
  return await response.json()
}

function positiveNumber(value) {
  const n = Number(value)
  return Number.isFinite(n) && n > 0 ? n : undefined
}

async function servingOrigin() {
  try {
    const self = await getJson(`${ORIGIN}/supervisor`, 2_500)
    if (self?.instance?.state === 'ready') return ORIGIN
  } catch { }
  try {
    const payload = await getJson(`${ORIGIN}/peers`, 2_500)
    for (const peer of Array.isArray(payload?.peers) ? payload.peers : []) {
      if (!peer || peer.self || peer.offline) continue
      if (peer?.probe?.supervisor?.instance?.state !== 'ready') continue
      const host = peer.ip || peer.host
      if (host) return `http://${host}:${peer.port || 47291}`
    }
  } catch { }
  return undefined
}

function unmarkedId(id) {
  return String(id).replace(/ \(running\)$/, '').replace(/, running\)$/, ')')
}

function keepRunningAliases(models, previous) {
  if (!previous?.length) return models
  const have = new Set(models.map(m => m.id))
  const extra = []
  for (const old of previous) {
    const oid = old?.id
    if (!oid || have.has(oid)) continue
    const canon = models.find(m => unmarkedId(m.id) === unmarkedId(oid))
    if (!canon) continue
    extra.push({ ...canon, id: oid })
    have.add(oid)
  }
  return extra.length ? models.concat(extra) : models
}

function efforts(id) {
  const name = String(id || '').toLowerCase()
  if (/-chat$/.test(name) || /-no-?think$/.test(name)) return false
  if (/(^|\/)qwen/.test(name)) return { low: 'low', medium: 'medium', high: 'high' }
  if (/(^|\/)(glm|deepseek|ds4)/.test(name)) return { high: 'high', max: 'max' }
  return undefined
}

async function discover() {
  const origin = await servingOrigin()
  if (!origin) return undefined
  const payload = await getJson(`${origin}/v1/models`, 8_000)
  const rows = Array.isArray(payload?.data) ? payload.data : []
  let runningVision
  if (rows.some(row => row?.vision === undefined)) {
    try {
      const reg = await getJson(`${origin}/models`, 8_000)
      runningVision = Boolean((Array.isArray(reg?.models) ? reg.models : []).find(row => row?.running === true)?.vision)
    } catch { }
  }
  return rows.flatMap((row) => {
    const listed = typeof row?.id === 'string' ? row.id.trim() : ''
    if (!listed) return []
    const id = unmarkedId(listed)
    const contextWindow = positiveNumber(row?.context_length) ?? positiveNumber(row?.top_provider?.context_length) ?? 128_000
    const advertised = positiveNumber(row?.top_provider?.max_completion_tokens)
    const levels = efforts(id)
    const vision = row?.vision !== undefined ? Boolean(row.vision) : runningVision
    const model = {
      id,
      name: `${id} (Jucee)`,
      contextWindow,
      maxTokens: Math.min(advertised ?? contextWindow, contextWindow, MAX_OUTPUT_CEILING),
      input: vision ? ['text', 'image'] : ['text'],
      ...(levels !== undefined ? { reasoningEfforts: levels } : {}),
    }
    return listed === id ? [model] : [model, { ...model, id: listed }]
  })
}

function installDiscovery(ctx) {
  ctx.inject(['settings'], (settingsCtx) => {
    let published = ''
    let polling = false
    const poll = async () => {
      if (polling || globalThis[TESTING] || globalThis[PUBLISHING]) return
      polling = true
      try {
        const found = await discover()
        if (!found || found.length === 0) return
        const settings = settingsCtx.settings
        const section = typeof settings.get === 'function'
          ? settings.get(SECTION)
          : settings.describe?.().find(d => d.ns === SECTION)?.value
        const current = section?.providers?.[ROUTE]
        const models = keepRunningAliases(found, current?.models)
        const print = JSON.stringify(models)
        if (print === published) return
        const route = current
          ? { models }
          : {
              displayName: 'Jucee',
              api: 'openai-completions',
              baseURL: `${ORIGIN}/v1`,
              headers: { Authorization: `Bearer ${process.env.JUCEE_API_KEY || 'jucee-local'}` },
              timeoutMs: 1_800_000,
              streamIdleTimeoutMs: 1_800_000,
              models,
            }
        globalThis[PUBLISHING] = true
        try {
          await settings.update(SECTION, { providers: { [ROUTE]: route } })
        } finally {
          globalThis[PUBLISHING] = false
        }
        published = print
        log(`jucee route now lists ${models.map(m => m.id).join(', ')}`)
      } catch (error) {
        log(`discovery: ${error}`)
      } finally {
        polling = false
      }
    }
    void poll()
    const timer = setInterval(() => { void poll() }, POLL_MS)
    timer.unref?.()
    settingsCtx.on('dispose', () => clearInterval(timer))
  })
}

function pkgVersion() {
  try {
    return JSON.parse(readFileSync(new URL('../package.json', import.meta.url))).version
  } catch {
    return ''
  }
}

export function apply(ctx) {
  log(`loaded: ${pkgVersion()} following ${ORIGIN}`)
  installDiscovery(ctx)
}
