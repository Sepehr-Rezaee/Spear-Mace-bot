'use strict'
// Bridge process: hosts one Mineflayer bot per arena and talks to Python over a
// local TCP socket using newline-delimited JSON.
//
//   node bridge/bridge.js --arenas 1 --mc-host 127.0.0.1 --mc-port 25565 --port 5555
//
// Node -> Python: {"type":"obs","a":arena,"t":tick,"s":{...raw state...}} every tick per arena
//                 {"type":"status", ...} on connect/disconnect, {"type":"stats", ...} every 10 s
// Python -> Node: {"type":"act","a":arena,"t":obsTick,"u":{...action...}}
//                 {"type":"reset_local","a":arena,"slot":0}
//                 {"type":"idle","a":arena}

const net = require('net')
const { installPreciseClock } = require('./timing')
const { ArenaAgent } = require('./agent')

function parseArgs (argv) {
  const out = {
    arenas: 1,
    mcHost: '127.0.0.1',
    mcPort: 25565,
    port: 5555,
    version: '1.21.11',
    prefix: 'agent',
    spacing: 256,
    centerY: -60,
    jabMode: 'stab_swing',
    opponents: 'zombie',
    firstArena: 0,
    speed: 1
  }
  for (let i = 2; i < argv.length; i++) {
    const k = argv[i].replace(/^--/, '').replace(/-([a-z])/g, (_, c) => c.toUpperCase())
    const v = argv[i + 1]
    if (v === undefined) break
    out[k] = isNaN(Number(v)) ? v : Number(v)
    i++
  }
  return out
}

const args = parseArgs(process.argv)
// must run before Mineflayer creates its physics timer
console.log('[bridge] clock: ' + installPreciseClock(50, args.speed))
const mineflayer = require('mineflayer')
let client = null // the Python socket
let rxBuf = ''
const agents = []
const damageTypeNames = []

function send (msg) {
  if (!client || client.destroyed) return
  client.write(JSON.stringify(msg) + '\n')
}

// Socket messages use local indices 0..arenas-1; names and positions use the global arena number
// (firstArena + i), so several bridges/trainers can share one server on different arenas.
function arenaCenter (i) {
  return { x: (args.firstArena + i) * args.spacing + 0.5, y: args.centerY, z: 0.5 }
}

function makeBot (i) {
  const username = `${args.prefix}${args.firstArena + i}`
  const bot = mineflayer.createBot({
    host: args.mcHost,
    port: args.mcPort,
    username,
    version: args.version,
    auth: 'offline',
    viewDistance: 'tiny',
    hideErrors: false
  })
  bot._client.on('registry_data', (p) => {
    if (p.id === 'minecraft:damage_type' || p.id === 'damage_type') {
      damageTypeNames.length = 0
      for (const e of p.entries) damageTypeNames.push(e.key.replace('minecraft:', ''))
    }
  })
  bot.once('spawn', () => {
    const agent = new ArenaAgent(bot, i, arenaCenter(i), {
      send,
      damageTypeNames,
      jabMode: args.jabMode,
      meleeReach: 3.0,
      opponentKinds: String(args.opponents).split(',')
    })
    agent.attach()
    agents[i] = agent
    console.log(`[bridge] ${username} spawned for arena ${i}`)
    send({ type: 'status', a: i, event: 'spawn', speed: args.speed })
  })
  bot.on('kicked', (reason) => console.log(`[bridge] ${username} kicked: ${JSON.stringify(reason)}`))
  bot.on('error', (err) => console.log(`[bridge] ${username} error: ${err && err.message}`))
  bot.on('end', (reason) => {
    console.log(`[bridge] ${username} disconnected (${reason}); reconnecting in 3 s`)
    agents[i] = null
    send({ type: 'status', a: i, event: 'end' })
    setTimeout(() => makeBot(i), 3000)
  })
  return bot
}

function handleMessage (msg) {
  const ag = agents[msg.a]
  if (!ag) return
  switch (msg.type) {
    case 'act':
      try { ag.applyAction(msg.u, msg.t) } catch (e) { console.log('[bridge] action error', e) }
      break
    case 'reset_local':
      ag.resetLocal()
      ag.idle()
      if (typeof msg.slot === 'number') ag.setSlot(msg.slot)
      break
    case 'idle':
      ag.idle()
      break
    case 'chat':
      ag.bot.chat(String(msg.text))
      break
  }
}

const server = net.createServer((sock) => {
  if (client && !client.destroyed) client.destroy()
  client = sock
  sock.setNoDelay(true)
  console.log('[bridge] python connected')
  for (let i = 0; i < args.arenas; i++) if (agents[i]) send({ type: 'status', a: i, event: 'spawn', speed: args.speed })
  sock.on('data', (chunk) => {
    rxBuf += chunk.toString()
    let nl
    while ((nl = rxBuf.indexOf('\n')) >= 0) {
      const line = rxBuf.slice(0, nl)
      rxBuf = rxBuf.slice(nl + 1)
      if (!line.trim()) continue
      try { handleMessage(JSON.parse(line)) } catch (e) { console.log('[bridge] bad message', e.message) }
    }
  })
  sock.on('close', () => {
    console.log('[bridge] python disconnected; bots idle')
    for (const ag of agents) if (ag) ag.idle()
  })
  sock.on('error', () => {})
})

server.listen(args.port, '127.0.0.1', () => {
  console.log(`[bridge] listening on 127.0.0.1:${args.port}; arenas ${args.firstArena}..${args.firstArena + args.arenas - 1} -> ${args.mcHost}:${args.mcPort}`)
  for (let i = 0; i < args.arenas; i++) setTimeout(() => makeBot(i), i * 1500)
})

setInterval(() => {
  const stats = agents.filter(Boolean).map((a) => a.popTickStats())
  if (!stats.length) return
  const line = stats.map((s) => `a${args.firstArena + s.arena}: ${s.ticks} ticks, mean ${s.meanMs && s.meanMs.toFixed(1)} ms, max ${s.maxMs} ms, late ${s.late}/${s.actions}`).join(' | ')
  console.log('[bridge] ' + line)
  send({ type: 'stats', stats })
}, 10000)
