'use strict'
// Flashback replay -> per-tick JSONL of the local player's fight against the dummy.
//   node bridge/flashback_parse.js <replay.zip | chunk.flashback> [--version 1.21.11] > ticks.jsonl
//
// Replay format (from the Flashback source, io/ReplayWriter.java):
//   int32 magic 0xD780E884 | varint nActions | nActions x identifier | int32 snapshotSize |
//   snapshot actions ... | actions ...      where each action = varint id | int32 size | payload
// Game packets are vanilla clientbound play packets (varint id + body) for the recorded version,
// so minecraft-protocol's deserializer decodes them. Flashback also writes synthetic packets for
// the local player every tick (entity data, equipment, swing, motion) and all entity positions
// (action/move_entities), which is what we need to rebuild (state, action) pairs.

const fs = require('fs')
const path = require('path')
const { createDeserializer } = require('minecraft-protocol/src/transforms/serializer')

const MAGIC = 0xD780E884 | 0

class Reader {
  constructor (buf) { this.buf = buf; this.pos = 0 }
  left () { return this.buf.length - this.pos }
  readInt () { const v = this.buf.readInt32BE(this.pos); this.pos += 4; return v }
  readVarInt () {
    let v = 0; let shift = 0; let b
    do {
      b = this.buf[this.pos++]
      v |= (b & 0x7f) << shift
      shift += 7
    } while (b & 0x80)
    return v | 0
  }
  readString () { const n = this.readVarInt(); const s = this.buf.toString('utf8', this.pos, this.pos + n); this.pos += n; return s }
  readDouble () { const v = this.buf.readDoubleBE(this.pos); this.pos += 8; return v }
  readFloat () { const v = this.buf.readFloatBE(this.pos); this.pos += 4; return v }
  readBool () { return this.buf[this.pos++] !== 0 }
  slice (n) { const s = this.buf.subarray(this.pos, this.pos + n); this.pos += n; return s }
}

function* iterActions (buf) {
  const r = new Reader(buf)
  const magic = r.readInt()
  if (magic !== MAGIC) throw new Error('not a Flashback chunk (bad magic)')
  const names = []
  const n = r.readVarInt()
  for (let i = 0; i < n; i++) names.push(r.readString())
  const snapSize = r.readInt()
  const snapEnd = r.pos + snapSize
  while (r.left() > 0) {
    const inSnapshot = r.pos < snapEnd
    const id = r.readVarInt()
    const size = r.readInt()
    const payload = r.slice(size)
    yield { name: names[id] || `unknown:${id}`, payload, inSnapshot }
  }
}

function loadChunks (file) {
  if (file.endsWith('.zip')) {
    const AdmZip = require('adm-zip')
    const zip = new AdmZip(file)
    let order = []
    const meta = zip.getEntry('metadata.json')
    if (meta) {
      try { order = Object.keys(JSON.parse(zip.readAsText(meta)).chunks || {}) } catch (e) {}
    }
    if (!order.length) {
      order = zip.getEntries().map((e) => e.entryName).filter((n) => /^c\d+\.flashback$/.test(n))
        .sort((a, b) => parseInt(a.slice(1)) - parseInt(b.slice(1)))
    }
    return order.map((n) => ({ name: n, buf: zip.readFile(zip.getEntry(n)) }))
  }
  return [{ name: path.basename(file), buf: fs.readFileSync(file) }]
}

class FightTracker {
  constructor (version, out) {
    this.mc = require('minecraft-data')(version)
    this.play = createDeserializer({ state: 'play', isServer: false, version })
    this.config = createDeserializer({ state: 'configuration', isServer: false, version })
    this.out = out
    this.tick = 0
    this.localId = -1
    this.ents = new Map()
    this.self = { health: 20, food: 20, saturation: 5, inv: new Array(46).fill(null), cooldowns: {}, absorption: 0 }
    this.damageTypes = []
    this.failures = {}
    this.packetCounts = {}
    this.resetEvents()
    const z = this.mc.entitiesByName.zombie
    this.healthIdx = z && z.metadataKeys ? z.metadataKeys.indexOf('health') : 9
    const p = this.mc.entitiesByName.player
    this.absorptionIdx = p && p.metadataKeys ? p.metadataKeys.indexOf('player_absorption') : 15
  }

  resetEvents () {
    this.ev = { swings: 0, wcThrows: 0, potionThrows: 0, pearlThrows: 0, oppDamageTypes: [], selfDamageTypes: [], oppPops: 0, oppDied: false,
      selfPops: 0, selfDied: false, mainChanges: [], offChanges: [], oppSpawned: false }
  }

  ent (id) {
    let e = this.ents.get(id)
    if (!e) { e = { id, kind: null, pos: null, yaw: 0, pitch: 0, onGround: true, vel: [0, 0, 0], health: null, shared: 0, living: 0, main: null, off: null }; this.ents.set(id, e) }
    return e
  }

  itemName (slot) {
    if (!slot || !slot.itemCount) return null
    const it = this.mc.items[slot.itemId]
    return it ? it.name : String(slot.itemId)
  }

  handle (a) {
    switch (a.name) {
      case 'flashback:action/next_tick': this.emit(); this.tick++; break
      case 'flashback:action/game_packet': this.gamePacket(a.payload); break
      case 'flashback:action/configuration_packet': this.configPacket(a.payload); break
      case 'flashback:action/move_entities': this.moveEntities(a.payload); break
      case 'flashback:action/create_local_player': this.createLocal(a.payload); break
      default: break
    }
  }

  configPacket (buf) {
    try {
      const { data } = this.config.parsePacketBuffer(buf)
      if (data.name === 'registry_data' && /damage_type$/.test(data.params.id)) {
        this.damageTypes = data.params.entries.map((e) => e.key.replace('minecraft:', ''))
      }
    } catch (e) { this.failures.config = (this.failures.config || 0) + 1 }
  }

  createLocal (buf) {
    const r = new Reader(buf)
    r.slice(16) // uuid
    const x = r.readDouble(); const y = r.readDouble(); const z = r.readDouble()
    const pitch = r.readFloat(); const yaw = r.readFloat()
    if (this.localId >= 0) { const e = this.ent(this.localId); e.pos = [x, y, z]; e.yaw = yaw; e.pitch = pitch; e.kind = 'player' }
  }

  moveEntities (buf) {
    const r = new Reader(buf)
    const levels = r.readVarInt()
    for (let l = 0; l < levels; l++) {
      r.readString() // dimension
      const count = r.readVarInt()
      for (let j = 0; j < count; j++) {
        const id = r.readVarInt()
        const x = r.readDouble(); const y = r.readDouble(); const z = r.readDouble()
        const yaw = r.readFloat(); const pitch = r.readFloat(); r.readFloat()
        const onGround = r.readBool()
        const e = this.ent(id)
        e.pos = [x, y, z]; e.yaw = yaw; e.pitch = pitch; e.onGround = onGround
      }
    }
  }

  gamePacket (buf) {
    let data
    try {
      data = this.play.parsePacketBuffer(buf).data
    } catch (e) {
      const id = buf.length ? buf[0] : -1
      this.failures[id] = (this.failures[id] || 0) + 1
      return
    }
    const p = data.params
    this.packetCounts[data.name] = (this.packetCounts[data.name] || 0) + 1
    switch (data.name) {
      case 'login': this.localId = p.entityId; this.ent(p.entityId).kind = 'player'; break
      case 'spawn_entity': {
        const info = this.mc.entities[p.type]
        const kind = info ? info.name : String(p.type)
        const e = this.ent(p.entityId)
        e.kind = kind; e.pos = [p.x, p.y, p.z]; e.health = null
        const me = this.ents.get(this.localId)
        const near = me && me.pos && Math.hypot(p.x - me.pos[0], p.y - me.pos[1], p.z - me.pos[2]) < 3
        if (kind === 'wind_charge' && (p.objectData === this.localId || near)) this.ev.wcThrows++
        if ((kind === 'splash_potion' || kind === 'potion') && (p.objectData === this.localId || near)) this.ev.potionThrows++
        if (kind === 'ender_pearl' && (p.objectData === this.localId || near)) this.ev.pearlThrows++
        if (kind === 'zombie') this.ev.oppSpawned = true
        break
      }
      case 'entity_metadata': {
        const e = this.ent(p.entityId)
        for (const m of p.metadata) {
          if (m.key === 0) e.shared = m.value
          else if (m.key === 8) e.living = m.value
          else if (m.key === this.healthIdx) e.health = m.value
          else if (p.entityId === this.localId && m.key === this.absorptionIdx) this.self.absorption = m.value
        }
        break
      }
      case 'entity_equipment': {
        const e = this.ent(p.entityId)
        for (const q of p.equipments) {
          const name = this.itemName(q.item)
          if (q.slot === 0) { if (e.main !== name && p.entityId === this.localId) this.ev.mainChanges.push(name); e.main = name }
          if (q.slot === 1) { if (e.off !== name && p.entityId === this.localId) this.ev.offChanges.push(name); e.off = name }
        }
        break
      }
      case 'animation':
        if (p.entityId === this.localId && (p.animation === 0 || p.animation === 3)) this.ev.swings++
        break
      case 'entity_velocity':
        this.ent(p.entityId).vel = [p.velocity.x, p.velocity.y, p.velocity.z]
        break
      case 'update_health':
        this.self.health = p.health; this.self.food = p.food; this.self.saturation = p.foodSaturation
        break
      case 'window_items':
        if (p.windowId === 0) p.items.forEach((it, i) => { this.self.inv[i] = it && it.itemCount ? { name: this.itemName(it), count: it.itemCount } : null })
        break
      case 'set_slot':
        if (p.windowId === 0 && p.slot >= 0 && p.slot < 46) this.self.inv[p.slot] = p.item && p.item.itemCount ? { name: this.itemName(p.item), count: p.item.itemCount } : null
        break
      case 'set_player_inventory':
        // player inventory index (0-8 hotbar, 9-35 main) -> container slot
        if (p.slotId >= 0 && p.slotId < 9) this.self.inv[36 + p.slotId] = p.contents && p.contents.itemCount ? { name: this.itemName(p.contents), count: p.contents.itemCount } : null
        break
      case 'set_cooldown':
        this.self.cooldowns[p.cooldownGroup.replace('minecraft:', '')] = { ticks: p.cooldownTicks, at: this.tick }
        break
      case 'damage_event': {
        const name = this.damageTypes[p.sourceTypeId] || String(p.sourceTypeId)
        if (p.entityId === this.localId) this.ev.selfDamageTypes.push(name)
        else if (this.oppId() === p.entityId) this.ev.oppDamageTypes.push(name)
        break
      }
      case 'entity_status':
        if (p.entityStatus === 35) {
          if (p.entityId === this.localId) this.ev.selfPops++
          else if (this.oppId() === p.entityId) this.ev.oppPops++
        } else if (p.entityStatus === 3) {
          if (p.entityId === this.localId) this.ev.selfDied = true
          else if (this.oppId() === p.entityId) this.ev.oppDied = true
        }
        break
      case 'entity_destroy':
        for (const id of p.entityIds) if (id !== this.localId) this.ents.delete(id)
        break
      default: break
    }
  }

  oppId () {
    const me = this.ents.get(this.localId)
    if (!me || !me.pos) return null
    let best = null; let bd = 48
    for (const e of this.ents.values()) {
      if (e.id === this.localId || !e.pos) continue
      if (e.kind !== 'zombie') continue // the dummy; other players in the replay are spectators
      const d = Math.hypot(e.pos[0] - me.pos[0], e.pos[2] - me.pos[2])
      if (d < bd) { bd = d; best = e.id }
    }
    return best
  }

  emit () {
    const me = this.ents.get(this.localId)
    if (!me || !me.pos) { this.resetEvents(); return }
    const oid = this.oppId()
    const o = oid !== null ? this.ents.get(oid) : null
    const counts = {}
    for (const it of this.self.inv) if (it) counts[it.name] = (counts[it.name] || 0) + it.count
    const hotbar = this.self.inv.slice(36, 45).map((it) => (it ? it.name : null))
    const cds = {}
    for (const g in this.self.cooldowns) {
      const c = this.self.cooldowns[g]
      cds[g] = Math.max(0, c.ticks - (this.tick - c.at))
    }
    const rec = {
      tick: this.tick,
      self: {
        pos: me.pos, yaw: me.yaw, pitch: me.pitch, onGround: me.onGround, vel: me.vel,
        health: this.self.health, food: this.self.food, saturation: this.self.saturation, absorption: this.self.absorption,
        held: me.main, offhand: me.off, sprinting: (me.shared & 0x08) !== 0, using: (me.living & 0x01) !== 0,
        hotbar, counts, cooldowns: cds
      },
      opp: o ? { present: true, id: o.id, kind: o.kind, pos: o.pos, health: o.health, onGround: o.onGround } : { present: false },
      ev: this.ev
    }
    this.out(rec)
    this.resetEvents()
  }
}

function main () {
  const args = process.argv.slice(2)
  let version = '1.21.11'
  const files = []
  for (let i = 0; i < args.length; i++) {
    if (args[i] === '--version') version = args[++i]
    else files.push(args[i])
  }
  if (!files.length) { console.error('usage: node flashback_parse.js <replay.zip|chunk.flashback> [--version 1.21.11]'); process.exit(2) }
  const write = (o) => process.stdout.write(JSON.stringify(o) + '\n')
  for (const f of files) {
    const tr = new FightTracker(version, (rec) => write({ type: 'tick', file: path.basename(f), ...rec }))
    let nActions = 0
    for (const chunk of loadChunks(f)) {
      for (const a of iterActions(chunk.buf)) { tr.handle(a); nActions++ }
    }
    write({ type: 'summary', file: path.basename(f), ticks: tr.tick, actions: nActions, localId: tr.localId,
      decodeFailures: tr.failures, packets: tr.packetCounts, damageTypes: tr.damageTypes.length })
  }
}

if (require.main === module) main()
module.exports = { iterActions, FightTracker, Reader, MAGIC }
