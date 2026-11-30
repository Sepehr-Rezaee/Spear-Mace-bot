'use strict'
// Offline tests for ArenaAgent using a stub bot (no Minecraft server needed).
// Checks packet order for same-tick tricks, the attack meter and fall distance.
//   node bridge/test_agent.js

const assert = require('assert')
const EventEmitter = require('events')
const { Vec3 } = require('vec3')
const { ArenaAgent, attributeValue, STAB_ACTION } = require('./agent')

function stubBot () {
  const bot = new EventEmitter()
  bot.registry = require('minecraft-data')('1.21.11')
  bot.username = 'agent0'
  bot.packets = []
  bot._client = new EventEmitter()
  bot._client.write = (name, data) => bot.packets.push([name, data])
  bot.entity = {
    id: 1,
    position: new Vec3(0.5, -60, 4.5),
    velocity: new Vec3(0, 0, 0),
    onGround: true,
    yaw: 0,
    pitch: 0,
    eyeHeight: 1.62,
    effects: {},
    attributes: {},
    metadata: []
  }
  const slots = new Array(46).fill(null)
  const item = (name, count = 1) => ({ name, count })
  slots[36] = item('wind_charge', 64)
  slots[37] = item('shield')
  slots[38] = item('mace')
  slots[39] = item('netherite_spear')
  slots[42] = item('splash_potion')
  slots[43] = item('splash_potion')
  slots[44] = item('totem_of_undying')
  slots[45] = item('totem_of_undying')
  bot.inventory = { slots }
  bot.quickBarSlot = 3
  bot.health = 20
  bot.food = 20
  bot.foodSaturation = 5
  bot.usingHeldItem = false
  bot.controls = {}
  bot.setControlState = (k, v) => { bot.controls[k] = v }
  bot.setQuickBarSlot = (i) => { bot.quickBarSlot = i; bot._client.write('held_item_slot', { slotId: i }) }
  bot.swingArm = () => bot._client.write('arm_animation', { hand: 0 })
  bot.attack = (e) => { bot._client.write('use_entity', { target: e.id, mouse: 1 }); bot.swingArm() }
  bot.look = (yaw, pitch) => { bot.entity.yaw = yaw; bot.entity.pitch = pitch }
  bot.blockAt = (p) => (p.y < -60 ? { boundingBox: 'block', position: new Vec3(Math.floor(p.x), -61, Math.floor(p.z)) } : { boundingBox: 'empty', position: p })
  const dummy = {
    id: 7,
    name: 'zombie',
    type: 'hostile',
    position: new Vec3(0.5, -60, 0.5),
    width: 0.6,
    height: 1.95,
    onGround: true,
    yaw: 0,
    metadata: []
  }
  dummy.metadata[9] = 20
  bot.entities = { 1: bot.entity, 7: dummy }
  return { bot, dummy }
}

function names (bot) { return bot.packets.map((p) => p[0] + (p[0] === 'block_dig' ? ':' + p[1].status : '')) }

let passed = 0
function test (name, fn) {
  try { fn(); passed++; console.log('ok   ' + name) } catch (e) { console.log('FAIL ' + name + '\n     ' + e.message); process.exitCode = 1 }
}

const base = { slot: -1, attack: 0, use: 0, throw: 0, item: 0, jump: 0, forward: 0, strafe: 0, sprint: 0, yawOff: 0, pitchMode: 0 }

test('snapshot finds the dummy and reports health and reach', () => {
  const { bot } = stubBot()
  const sent = []
  const ag = new ArenaAgent(bot, 0, { x: 0.5, y: -60, z: 0.5 }, { send: (m) => sent.push(m) })
  ag.attach()
  bot.emit('physicsTick')
  const s = sent[0].s
  assert.strictEqual(s.opp.present, true)
  assert.strictEqual(s.opp.health, 20)
  assert.ok(s.opp.reach > 3.4 && s.opp.reach < 4.0, 'reach ' + s.opp.reach)
  assert.strictEqual(s.self.held, 'netherite_spear')
  assert.strictEqual(s.self.counts.wind_charge, 64)
  assert.strictEqual(s.self.offhand, 'totem_of_undying')
})

test('a player standing nearer than the dummy is not taken as the opponent', () => {
  const { bot } = stubBot()
  bot.entities[9] = { id: 9, type: 'player', username: 'Seppy', name: 'player', position: new Vec3(0.5, -60, 3.5), width: 0.6, height: 1.8, metadata: [] }
  const sent = []
  const ag = new ArenaAgent(bot, 0, { x: 0.5, y: -60, z: 0.5 }, { send: (m) => sent.push(m) })
  ag.attach(); bot.emit('physicsTick')
  assert.strictEqual(sent[0].s.opp.id, 7)
})

test('spear jab sends look, then STAB, then swing', () => {
  const { bot } = stubBot()
  const ag = new ArenaAgent(bot, 0, { x: 0.5, y: -60, z: 0.5 }, { send: () => {} })
  ag.attach(); bot.emit('physicsTick'); bot.packets = []
  ag.applyAction(Object.assign({}, base, { attack: 1 }))
  assert.deepStrictEqual(names(bot), ['look', 'block_dig:' + STAB_ACTION, 'arm_animation'])
})

test('attribute swap: slot change precedes the mace hit in the same tick', () => {
  const { bot } = stubBot()
  bot.entity.position = new Vec3(0.5, -57, 1.6) // above and close to the dummy
  bot.entity.onGround = false
  const ag = new ArenaAgent(bot, 0, { x: 0.5, y: -60, z: 0.5 }, { send: () => {} })
  ag.attach(); bot.emit('physicsTick')
  ag.fall = 3.0
  bot.packets = []
  ag.applyAction(Object.assign({}, base, { slot: 2, attack: 1 }))
  assert.deepStrictEqual(names(bot), ['look', 'held_item_slot', 'use_entity', 'arm_animation'])
  assert.strictEqual(ag.ev.attacksSent[0], 'mace_smash')
})

test('reach swap: spear -> mace hit lands out to 4.5 blocks, plain mace only to 3', () => {
  const { bot } = stubBot()
  bot.entity.position = new Vec3(0.5, -60, 4.3) // reach ~3.7 from eye to hitbox
  const ag = new ArenaAgent(bot, 0, { x: 0.5, y: -60, z: 0.5 }, { send: () => {} })
  ag.attach(); bot.emit('physicsTick'); ag.fall = 3.0
  bot.packets = []
  ag.applyAction(Object.assign({}, base, { slot: 2, attack: 1 })) // from the spear (slot 3)
  assert.ok(names(bot).includes('use_entity'), 'swapped mace hit should be sent: ' + names(bot))
  bot.packets = []
  bot.emit('physicsTick')
  ag.applyAction(Object.assign({}, base, { attack: 1 })) // already holding the mace
  assert.ok(!names(bot).includes('use_entity'), 'unswapped mace hit at 3.7 should be a miss')
})

test('lunge swap: from the wind charge, swap to spear and STAB in one tick', () => {
  const { bot } = stubBot()
  bot.quickBarSlot = 0 // holding the wind charge
  const sent = []
  const ag = new ArenaAgent(bot, 0, { x: 0.5, y: -60, z: 0.5 }, { send: (m) => sent.push(m) })
  ag.attach()
  for (let i = 0; i < 6; i++) bot.emit('physicsTick')
  assert.strictEqual(sent[sent.length - 1].s.self.meter, 1, 'wind charge meter fills in 5 ticks')
  bot.packets = []
  ag.applyAction(Object.assign({}, base, { slot: 3, attack: 1 }))
  assert.deepStrictEqual(names(bot), ['look', 'held_item_slot', 'block_dig:' + STAB_ACTION, 'arm_animation'])
})

test('potion macro splashes the requested hotbar slot looking down, then returns', () => {
  const { bot } = stubBot()
  const ag = new ArenaAgent(bot, 0, { x: 0.5, y: -60, z: 0.5 }, { send: () => {} })
  ag.attach(); bot.emit('physicsTick'); bot.packets = []
  ag.applyAction(Object.assign({}, base, { item: 2, itemSlot: 6 }))
  assert.deepStrictEqual(names(bot), ['look', 'held_item_slot', 'look', 'use_item', 'look', 'held_item_slot'])
  assert.strictEqual(bot.packets[1][1].slotId, 6)
  assert.ok(bot.packets[3][1].rotation.y > 89)
  assert.strictEqual(bot.quickBarSlot, 3)
})

test('wind charge + swap to mace in one tick: wc slot, use, mace slot', () => {
  const { bot } = stubBot()
  const ag = new ArenaAgent(bot, 0, { x: 0.5, y: -60, z: 0.5 }, { send: () => {} })
  ag.attach(); bot.emit('physicsTick'); bot.packets = []
  ag.applyAction(Object.assign({}, base, { throw: 1, slot: 2, pitchMode: 3, jump: 1 }))
  assert.deepStrictEqual(names(bot), ['look', 'held_item_slot', 'use_item', 'held_item_slot'])
  assert.strictEqual(bot.packets[1][1].slotId, 0)
  assert.strictEqual(bot.packets[3][1].slotId, 2)
  assert.ok(bot.packets[2][1].rotation.y > 89, 'should look straight down when throwing')
  assert.strictEqual(bot.controls.jump, true)
})

test('wind charge with slot=keep returns to the previous slot', () => {
  const { bot } = stubBot()
  const ag = new ArenaAgent(bot, 0, { x: 0.5, y: -60, z: 0.5 }, { send: () => {} })
  ag.attach(); bot.emit('physicsTick'); bot.packets = []
  ag.applyAction(Object.assign({}, base, { throw: 1 }))
  assert.strictEqual(bot.quickBarSlot, 3)
  assert.deepStrictEqual(names(bot), ['look', 'held_item_slot', 'use_item', 'held_item_slot'])
})

test('meter: slot change resets at the end of the tick, attack resets immediately', () => {
  const { bot } = stubBot()
  const sent = []
  const ag = new ArenaAgent(bot, 0, { x: 0.5, y: -60, z: 0.5 }, { send: (m) => sent.push(m) })
  ag.attach()
  for (let i = 0; i < 30; i++) bot.emit('physicsTick')
  assert.strictEqual(sent[sent.length - 1].s.self.meter, 1)
  ag.applyAction(Object.assign({}, base, { slot: 2 }))
  bot.emit('physicsTick')
  const m = sent[sent.length - 1].s.self.meter
  assert.ok(m < 0.1, 'meter after swap ' + m)
})

test('fall distance accumulates while falling and resets on landing', () => {
  const { bot } = stubBot()
  const ag = new ArenaAgent(bot, 0, { x: 0.5, y: -60, z: 0.5 }, { send: () => {} })
  ag.attach()
  bot.entity.onGround = false
  bot.entity.position = new Vec3(0.5, -50, 4.5); bot.emit('physicsTick')
  bot.entity.position = new Vec3(0.5, -51, 4.5); bot.emit('physicsTick')
  bot.entity.position = new Vec3(0.5, -53.5, 4.5); bot.emit('physicsTick')
  assert.ok(Math.abs(ag.fall - 3.5) < 1e-9, 'fall ' + ag.fall)
  bot.entity.onGround = true
  bot.entity.position = new Vec3(0.5, -60, 4.5); bot.emit('physicsTick')
  assert.strictEqual(ag.fall, 0)
})

test('totem pop and damage events are attributed to the opponent', () => {
  const { bot } = stubBot()
  const sent = []
  const ag = new ArenaAgent(bot, 0, { x: 0.5, y: -60, z: 0.5 }, { send: (m) => sent.push(m), damageTypeNames: ['generic', 'mace_smash'] })
  ag.attach(); bot.emit('physicsTick')
  bot._client.emit('damage_event', { entityId: 7, sourceTypeId: 1 })
  bot._client.emit('entity_status', { entityId: 7, entityStatus: 35 })
  bot.emit('physicsTick')
  const ev = sent[sent.length - 1].s.ev
  assert.strictEqual(ev.oppTotemPops, 1)
  assert.deepStrictEqual(ev.oppDamageTypes, ['mace_smash'])
})

test('1.21.11 entity_velocity (lpVec3, blocks/tick) is applied unscaled, so Lunge moves the bot', () => {
  const { bot } = stubBot()
  const ag = new ArenaAgent(bot, 0, { x: 0.5, y: -60, z: 0.5 }, { send: () => {} })
  ag.attach()
  bot._client.emit('entity_velocity', { entityId: 1, velocity: { x: 0, y: 0.1, z: -1.4 } })
  assert.ok(Math.abs(bot.entity.velocity.z + 1.4) < 1e-9, 'velocity z ' + bot.entity.velocity.z)
})

test('attacking while right click is held releases it first, then re-holds if asked', () => {
  const { bot } = stubBot()
  const ag = new ArenaAgent(bot, 0, { x: 0.5, y: -60, z: 0.5 }, { send: () => {} })
  ag.attach(); bot.emit('physicsTick')
  bot.usingHeldItem = true
  bot.packets = []
  ag.applyAction(Object.assign({}, base, { attack: 1, use: 1 }))
  assert.deepStrictEqual(names(bot), ['look', 'block_dig:5', 'block_dig:' + STAB_ACTION, 'arm_animation', 'use_item'])
})

test('attributeValue applies modifier operations', () => {
  const v = attributeValue({ value: 4, modifiers: [{ amount: -3.4, operation: 0 }] }, 1)
  assert.ok(Math.abs(v - 0.6) < 1e-9)
})

console.log(`${passed} passed`)
