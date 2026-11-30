'use strict'
// One ArenaAgent wraps one Mineflayer bot fighting in one arena.
// Every physics tick (20 Hz) it snapshots the raw fight state and hands it to
// the Python side. Actions from Python are executed as soon as they arrive,
// with packet order chosen so same-tick tricks (attribute swaps) are possible:
//   look -> [wind charge macro] -> [item macro] -> slot change -> attack -> use

const { Vec3 } = require('vec3')

const STAB_ACTION = 7 // ServerboundPlayerActionPacket.Action.STAB (1.21.11 spear jab)
const SWAP_OFFHAND_ACTION = 6 // SWAP_ITEM_WITH_OFFHAND
const RELEASE_USE_ACTION = 5 // RELEASE_USE_ITEM
const TOTEM_POP_STATUS = 35
const DEATH_STATUS = 3

const toDeg = (r) => (r * 180) / Math.PI
const toRad = (d) => (d * Math.PI) / 180
// Mineflayer stores yaw/pitch in radians with its own convention; the protocol uses
// "notchian" degrees. Same conversions as mineflayer/lib/conversions.js.
const toNotchianYaw = (yaw) => toDeg(Math.PI - yaw)
const toNotchianPitch = (pitch) => toDeg(-pitch)

function clamp (x, lo, hi) { return Math.max(lo, Math.min(hi, x)) }

// Effective attribute value from a prismarine-entity attribute record.
function attributeValue (attr, fallback) {
  if (!attr || typeof attr.value !== 'number') return fallback
  let base = attr.value
  const mods = attr.modifiers || []
  for (const m of mods) if (m.operation === 0) base += m.amount
  let total = base
  for (const m of mods) if (m.operation === 1) total += base * m.amount
  for (const m of mods) if (m.operation === 2) total *= 1 + m.amount
  return total
}

// Attack speeds (attacks per second) of the item held during the last tick. The server's attribute
// update arrives a tick after a swap, so a table is more exact for same-tick swaps. Anything that is
// not a weapon (wind charge, shield, ...) uses the base player speed 4.0, i.e. a full meter in 5 ticks,
// which is what makes lunge swaps (wind charge -> spear + jab in one tick) work.
const ATTACK_SPEED = {
  mace: 0.6,
  netherite_spear: 0.87,
  diamond_spear: 0.95,
  default: 4.0
}
const FALLBACK_ATTACK_SPEED = ATTACK_SPEED

function effectKey (name) {
  return String(name).replace(/([a-z])([A-Z])/g, '$1_$2').toLowerCase()
}

class ArenaAgent {
  /**
   * @param {object} bot mineflayer bot
   * @param {number} arena arena index
   * @param {{x:number,y:number,z:number}} center arena center (dummy spawn)
   * @param {object} opts {opponentRadius, send(msg)}
   */
  constructor (bot, arena, center, opts) {
    this.bot = bot
    this.arena = arena
    this.center = new Vec3(center.x, center.y, center.z)
    // opponentKinds: which entities count as the opponent. The armored dummy is a zombie; players
    // (e.g. a human watching the arena) are ignored unless 'player' is listed.
    this.opts = Object.assign({ opponentRadius: 48, opponentKinds: ['zombie'] }, opts)
    this.send = opts.send || (() => {})
    this.damageTypeNames = opts.damageTypeNames || []
    this.healthIdx = 9
    this.tick = 0
    this.resetLocal()
    this.tickStats = { n: 0, sumMs: 0, maxMs: 0, late: 0, acts: 0, lastMs: null }
  }

  resetLocal () {
    this.fall = 0
    this.prevPos = null
    this.ticksSinceAttackReset = 100
    this.pendingMeterReset = false
    this.useTicks = 0
    this.cooldowns = {} // group -> {ticks, at}
    this.effectsAt = {} // effect id -> tick received
    this.opp = { id: null, prevPos: null, prevHealth: null }
    this.ev = this.emptyEvents()
    this.prevHealth = null
    this.prevAbsorption = 0
    this.lastAction = null
    this.lastActionTick = -1
    this.actionLog = [] // what was actually executed this tick (for technique detectors)
  }

  emptyEvents () {
    return {
      oppTotemPops: 0,
      oppDied: false,
      oppDamageTypes: [],
      selfTotemPops: 0,
      selfDied: false,
      selfDamageTypes: [],
      attacksSent: [],
      slotChanges: 0,
      windCharges: 0,
      potions: 0,
      retotems: 0
    }
  }

  attach () {
    const bot = this.bot
    const reg = bot.registry
    const keys = reg.entitiesByName.zombie && reg.entitiesByName.zombie.metadataKeys
    if (keys && keys.indexOf('health') >= 0) this.healthIdx = keys.indexOf('health')

    bot.on('physicsTick', () => this.onPhysicsTick())

    // Since 1.21.9 entity_velocity carries an lpVec3 already in blocks/tick, but Mineflayer 4.39
    // still divides it by 8000, which shrinks server pushes (Lunge, hit knockback) to nothing.
    // This listener runs after Mineflayer's and writes the correct velocity.
    const velType = JSON.stringify(reg.protocol.play.toClient.types.packet_entity_velocity || '')
    if (velType.includes('lpVec3')) {
      bot._client.on('entity_velocity', (p) => {
        const e = bot.entity && p.entityId === bot.entity.id ? bot.entity : bot.entities[p.entityId]
        if (e && e.velocity) e.velocity.set(p.velocity.x, p.velocity.y, p.velocity.z)
      })
    }

    bot._client.on('entity_status', (p) => {
      if (p.entityStatus === TOTEM_POP_STATUS) {
        if (bot.entity && p.entityId === bot.entity.id) this.ev.selfTotemPops++
        else if (p.entityId === this.opp.id) this.ev.oppTotemPops++
      } else if (p.entityStatus === DEATH_STATUS && p.entityId === this.opp.id) {
        this.ev.oppDied = true
      }
    })

    bot._client.on('damage_event', (p) => {
      const name = this.damageTypeNames[p.sourceTypeId] || String(p.sourceTypeId)
      if (bot.entity && p.entityId === bot.entity.id) this.ev.selfDamageTypes.push(name)
      else if (p.entityId === this.opp.id) this.ev.oppDamageTypes.push(name)
    })

    bot._client.on('set_cooldown', (p) => {
      this.cooldowns[p.cooldownGroup] = { ticks: p.cooldownTicks, at: this.tick }
    })

    bot.on('entityEffect', (entity, effect) => {
      if (bot.entity && entity === bot.entity) this.effectsAt[effect.id] = this.tick
    })

    bot.on('death', () => { this.ev.selfDied = true })
  }

  // ---------------------------------------------------------------- observation
  findOpponent () {
    const bot = this.bot
    let best = null
    let bestD = Infinity
    if (this.opp.id !== null) {
      const e = bot.entities[this.opp.id]
      if (e && e.isValid !== false && e.position.distanceTo(this.center) < this.opts.opponentRadius) return e
    }
    for (const id in bot.entities) {
      const e = bot.entities[id]
      if (!e || e === bot.entity) continue
      const kinds = this.opts.opponentKinds
      const isZombie = e.name === 'zombie' && kinds.includes('zombie')
      const isPlayer = e.type === 'player' && e.username !== bot.username && kinds.includes('player')
      if (!isZombie && !isPlayer) continue
      const d = e.position.distanceTo(this.center)
      if (d < this.opts.opponentRadius && d < bestD) { best = e; bestD = d }
    }
    return best
  }

  heightAboveGround (pos) {
    const bot = this.bot
    for (let k = 0; k < 48; k++) {
      const b = bot.blockAt(new Vec3(pos.x, pos.y - k - 0.001, pos.z))
      if (b && b.boundingBox === 'block') return Math.max(0, pos.y - (b.position.y + 1))
    }
    return 48
  }

  // distance from the bot's eye to the closest point of the target's hitbox
  reachDistance (e) {
    const eye = this.bot.entity.position.offset(0, this.bot.entity.eyeHeight || 1.62, 0)
    const w = (e.width || 0.6) / 2
    const h = e.height || 1.95
    const cx = clamp(eye.x, e.position.x - w, e.position.x + w)
    const cy = clamp(eye.y, e.position.y, e.position.y + h)
    const cz = clamp(eye.z, e.position.z - w, e.position.z + w)
    return Math.sqrt((eye.x - cx) ** 2 + (eye.y - cy) ** 2 + (eye.z - cz) ** 2)
  }

  inventorySummary () {
    const inv = this.bot.inventory
    const counts = {}
    const hotbar = []
    for (let i = 0; i < 9; i++) {
      const it = inv.slots[36 + i]
      hotbar.push(it ? it.name : null)
    }
    for (const it of inv.slots) {
      if (!it) continue
      counts[it.name] = (counts[it.name] || 0) + it.count
    }
    const off = inv.slots[45]
    return { counts, hotbar, offhand: off ? off.name : null }
  }

  attackSpeed (heldName) {
    return ATTACK_SPEED[heldName] || ATTACK_SPEED.default
  }

  snapshot () {
    const bot = this.bot
    const me = bot.entity
    const pos = me.position
    const vel = me.velocity
    const inv = this.inventorySummary()
    const held = inv.hotbar[bot.quickBarSlot]
    const atkSpeed = this.attackSpeed(held)
    const period = 20 / atkSpeed
    const meter = clamp((this.ticksSinceAttackReset + 0.5) / period, 0, 1)

    const cds = {}
    for (const g in this.cooldowns) {
      const c = this.cooldowns[g]
      cds[g.replace('minecraft:', '')] = Math.max(0, c.ticks - (this.tick - c.at))
    }
    const effects = {}
    for (const id in (me.effects || {})) {
      const e = me.effects[id]
      const info = bot.registry.effects && bot.registry.effects[id]
      const name = info ? effectKey(info.name) : String(id)
      const at = this.effectsAt[id] !== undefined ? this.effectsAt[id] : this.tick
      effects[name] = { amp: e.amplifier, left: Math.max(0, e.duration - (this.tick - at)) }
    }
    let absorption = 0
    const pkeys = bot.registry.entitiesByName.player && bot.registry.entitiesByName.player.metadataKeys
    if (pkeys && me.metadata) {
      const ai = pkeys.indexOf('player_absorption')
      if (ai >= 0 && typeof me.metadata[ai] === 'number') absorption = me.metadata[ai]
    }

    const state = {
      t: this.tick,
      ms: Date.now(),
      self: {
        pos: [pos.x, pos.y, pos.z],
        vel: [vel.x, vel.y, vel.z],
        onGround: !!me.onGround,
        yaw: me.yaw,
        pitch: me.pitch,
        health: bot.health,
        food: bot.food,
        saturation: bot.foodSaturation,
        absorption,
        slot: bot.quickBarSlot,
        held,
        hotbar: inv.hotbar,
        offhand: inv.offhand,
        counts: inv.counts,
        using: !!bot.usingHeldItem,
        useTicks: this.useTicks,
        meter,
        atkSpeed,
        ticksSinceAttack: this.ticksSinceAttackReset,
        fall: this.fall,
        height: this.heightAboveGround(pos),
        cooldowns: cds,
        effects
      },
      opp: { present: false },
      ev: this.ev,
      act: this.actionLog
    }

    const e = this.findOpponent()
    if (e) {
      const prev = this.opp.id === e.id ? this.opp.prevPos : null
      const ov = prev ? [e.position.x - prev.x, e.position.y - prev.y, e.position.z - prev.z] : [0, 0, 0]
      let health = e.metadata ? e.metadata[this.healthIdx] : undefined
      if (typeof health !== 'number') health = typeof e.health === 'number' ? e.health : null
      let blocking = false
      const lf = e.metadata ? e.metadata[8] : undefined // living_entity_flags: bit0 = using item
      if (typeof lf === 'number') blocking = (lf & 1) === 1
      state.opp = {
        present: true,
        id: e.id,
        kind: e.name,
        pos: [e.position.x, e.position.y, e.position.z],
        vel: ov,
        yaw: e.yaw,
        onGround: !!e.onGround,
        health,
        usingItem: blocking,
        reach: this.reachDistance(e),
        height: e.height || 1.95
      }
      this.opp.id = e.id
      this.opp.prevPos = e.position.clone()
    } else {
      this.opp.id = null
      this.opp.prevPos = null
    }
    return state
  }

  onPhysicsTick () {
    const bot = this.bot
    const now = Date.now()
    if (this.tickStats.lastMs !== null) {
      const dt = now - this.tickStats.lastMs
      this.tickStats.n++
      this.tickStats.sumMs += dt
      this.tickStats.maxMs = Math.max(this.tickStats.maxMs, dt)
    }
    this.tickStats.lastMs = now
    this.tick++

    // attack meter bookkeeping: a slot change resets the meter at the end of the tick it happened in
    if (this.pendingMeterReset) { this.ticksSinceAttackReset = 0; this.pendingMeterReset = false } else this.ticksSinceAttackReset++
    this.useTicks = bot.usingHeldItem ? this.useTicks + 1 : 0

    // fall distance, same rule as vanilla: accumulate while moving down, reset on ground
    const pos = bot.entity.position
    if (this.prevPos) {
      const dy = pos.y - this.prevPos.y
      const jump = pos.distanceTo(this.prevPos)
      if (jump > 8) this.fall = 0 // teleport
      else if (bot.entity.onGround) this.fall = 0
      else if (dy < 0) this.fall -= dy
    }
    this.prevPos = pos.clone()

    const state = this.snapshot()
    this.send({ type: 'obs', a: this.arena, t: this.tick, s: state })
    this.ev = this.emptyEvents()
    this.actionLog = []
  }

  // ---------------------------------------------------------------- actions
  hotbarIndexOf (name) {
    const inv = this.bot.inventory
    for (let i = 0; i < 9; i++) {
      const it = inv.slots[36 + i]
      if (it && it.name === name) return i
    }
    return -1
  }

  setSlot (i) {
    if (i < 0 || i > 8 || i === this.bot.quickBarSlot) return false
    this.bot.setQuickBarSlot(i)
    this.ev.slotChanges++
    this.pendingMeterReset = true
    return true
  }

  sendLook (yaw, pitch) {
    const me = this.bot.entity
    this.bot._client.write('look', {
      yaw: toNotchianYaw(yaw),
      pitch: toNotchianPitch(pitch),
      onGround: !!me.onGround,
      flags: { onGround: !!me.onGround, hasHorizontalCollision: false }
    })
  }

  sendUseItem () {
    const me = this.bot.entity
    this._seq = (this._seq || 1000) + 1
    this.bot._client.write('use_item', {
      hand: 0,
      sequence: this._seq,
      rotation: { x: toNotchianYaw(me.yaw), y: toNotchianPitch(me.pitch) }
    })
  }

  sendPlayerAction (status) {
    this.bot._client.write('block_dig', { status, location: new Vec3(0, 0, 0), face: 0, sequence: 0 })
  }

  targetAngles () {
    const bot = this.bot
    const e = this.opp.id !== null ? bot.entities[this.opp.id] : null
    if (!e) return { yaw: bot.entity.yaw, pitch: 0, have: false }
    const eye = bot.entity.position.offset(0, bot.entity.eyeHeight || 1.62, 0)
    const tgt = e.position.offset(0, (e.height || 1.95) * 0.6, 0)
    const d = tgt.minus(eye)
    const yaw = Math.atan2(-d.x, -d.z)
    const pitch = Math.atan2(d.y, Math.sqrt(d.x * d.x + d.z * d.z))
    return { yaw, pitch, have: true }
  }

  /**
   * a = {slot:-1|0..8, attack, use, throw, item:0|1|2, jump, forward:-1|0|1,
   *      strafe:-1|0|1, sprint, yawOff:deg, pitchMode:0..4, jabMode?:string}
   */
  applyAction (a, obsTick) {
    const bot = this.bot
    if (!bot.entity) return
    this.tickStats.acts++
    if (obsTick !== undefined && obsTick < this.tick) this.tickStats.late++
    const log = { t: this.tick, a }

    // 1. movement keys (take effect on the next physics step)
    bot.setControlState('forward', a.forward > 0)
    bot.setControlState('back', a.forward < 0)
    bot.setControlState('left', a.strafe < 0)
    bot.setControlState('right', a.strafe > 0)
    bot.setControlState('jump', !!a.jump)
    bot.setControlState('sprint', !!a.sprint)

    // 2. aim relative to the opponent, sent right away so the server rotation is current
    const tg = this.targetAngles()
    let yaw = tg.yaw + toRad(a.yawOff || 0)
    let pitch
    switch (a.pitchMode | 0) {
      case 1: pitch = tg.pitch + toRad(12); break
      case 2: pitch = tg.pitch - toRad(12); break
      case 3: pitch = -Math.PI / 2 + 1e-3; break // straight down (wind charge at feet)
      case 4: pitch = 0; break // level (max lunge distance)
      default: pitch = tg.pitch
    }
    pitch = clamp(pitch, -Math.PI / 2 + 1e-3, Math.PI / 2 - 1e-3)
    bot.look(yaw, pitch, true)
    this.sendLook(bot.entity.yaw, bot.entity.pitch)
    yaw = bot.entity.yaw
    pitch = bot.entity.pitch

    const startSlot = bot.quickBarSlot
    const startItem = bot.inventory.slots[36 + startSlot]
    log.from = startItem ? startItem.name : null
    let macroUsed = false

    // 3. wind charge macro: select wind charge, use it, switch back below
    if (a.throw) {
      const i = this.hotbarIndexOf('wind_charge')
      if (i >= 0) {
        this.setSlot(i)
        this.sendUseItem()
        this.ev.windCharges++
        log.wind = true
        macroUsed = true
      }
    }

    // 4. item macro: 1 = put a totem back in the offhand, 2/3 = splash the potion in hotbar slot a.itemSlot
    if (a.item === 1) {
      const i = this.hotbarIndexOf('totem_of_undying')
      if (i >= 0) {
        this.setSlot(i)
        this.sendPlayerAction(SWAP_OFFHAND_ACTION)
        this.ev.retotems++
        log.retotem = true
        macroUsed = true
      }
    } else if (a.item === 2 || a.item === 3) {
      let i = typeof a.itemSlot === 'number' ? a.itemSlot : this.hotbarIndexOf('splash_potion')
      const it = i >= 0 ? bot.inventory.slots[36 + i] : null
      if (!it || it.name !== 'splash_potion') i = -1
      if (i >= 0) {
        this.setSlot(i)
        this.sendLook(yaw, -Math.PI / 2 + 1e-3)
        bot.entity.pitch = -Math.PI / 2 + 1e-3
        this.sendUseItem()
        bot.entity.pitch = pitch
        this.sendLook(yaw, pitch)
        this.ev.potions++
        log.potion = true
        macroUsed = true
      }
    }

    // 5. weapon slot (attribute swaps happen when this and the attack share a tick)
    if (a.slot >= 0) this.setSlot(a.slot)
    else if (macroUsed) this.setSlot(startSlot)
    if (bot.quickBarSlot !== startSlot) log.swapped = true

    // 6. attack with whatever is in hand now. Vanilla does not attack while an item is in use (shield
    //    raised, spear charging), so let go of right click first, the way a player would.
    if (a.attack && bot.usingHeldItem) {
      this.sendPlayerAction(RELEASE_USE_ACTION)
      bot.usingHeldItem = false
    }
    if (a.attack) {
      const held = bot.inventory.slots[36 + bot.quickBarSlot]
      const heldName = held ? held.name : null
      const e = this.opp.id !== null ? bot.entities[this.opp.id] : null
      if (heldName && heldName.endsWith('_spear')) {
        const mode = a.jabMode || this.opts.jabMode || 'stab_swing'
        if (mode === 'attack_entity' && e) bot.attack(e)
        else if (mode === 'swing_stab') { bot.swingArm(); this.sendPlayerAction(STAB_ACTION) } else { this.sendPlayerAction(STAB_ACTION); bot.swingArm() }
        this.ev.attacksSent.push('jab')
        log.attack = 'jab'
      } else if (e && this.reachDistance(e) <= this.meleeReachFor(startSlot)) {
        bot.attack(e)
        this.ev.attacksSent.push(heldName === 'mace' ? (this.fall > 1.5 ? 'mace_smash' : 'mace') : 'melee')
        log.attack = heldName === 'mace' ? 'mace' : 'melee'
      } else {
        bot.swingArm()
        this.ev.attacksSent.push('miss')
        log.attack = 'miss'
      }
      this.ticksSinceAttackReset = 0
      log.fall = this.fall
    }

    // 7. hold / release right click (spear charge, or shield with a non-usable main hand)
    if (a.use && !bot.usingHeldItem) {
      this.sendUseItem()
      bot.usingHeldItem = true
    } else if (!a.use && bot.usingHeldItem) {
      this.sendPlayerAction(RELEASE_USE_ACTION)
      bot.usingHeldItem = false
    }

    this.lastAction = a
    this.lastActionTick = this.tick
    this.actionLog.push(log)
  }

  // A mace hit swapped from the spear in the same tick keeps the spear's reach (reach swap).
  meleeReachFor (startSlot) {
    const it = this.bot.inventory.slots[36 + startSlot]
    if (it && it.name.endsWith('_spear')) return this.opts.spearReach || 4.5
    return this.opts.meleeReach || 3.0
  }

  idle () {
    const bot = this.bot
    for (const k of ['forward', 'back', 'left', 'right', 'jump', 'sprint']) bot.setControlState(k, false)
    if (bot.usingHeldItem) { this.sendPlayerAction(RELEASE_USE_ACTION); bot.usingHeldItem = false }
  }

  popTickStats () {
    const s = this.tickStats
    const out = {
      arena: this.arena,
      ticks: s.n,
      meanMs: s.n ? s.sumMs / s.n : null,
      maxMs: s.maxMs,
      actions: s.acts,
      late: s.late
    }
    this.tickStats = { n: 0, sumMs: 0, maxMs: 0, late: 0, acts: 0, lastMs: s.lastMs }
    return out
  }
}

module.exports = { ArenaAgent, attributeValue, effectKey, toNotchianYaw, toNotchianPitch, STAB_ACTION, ATTACK_SPEED }
