'use strict'
// Builds a synthetic Flashback chunk with the same binary layout Flashback writes and checks
// that the parser recovers ticks, the local player, the dummy, swings, equipment changes,
// wind-charge throws, damage types and totem pops.   node bridge/test_flashback.js

const assert = require('assert')
const { createSerializer } = require('minecraft-protocol/src/transforms/serializer')
const { iterActions, FightTracker, MAGIC } = require('./flashback_parse')

const V = '1.21.11'
const mc = require('minecraft-data')(V)
const play = createSerializer({ state: 'play', isServer: true, version: V })
const conf = createSerializer({ state: 'configuration', isServer: true, version: V })

function varint (n) {
  const out = []
  do { let b = n & 0x7f; n >>>= 7; if (n) b |= 0x80; out.push(b) } while (n)
  return Buffer.from(out)
}
function str (s) { const b = Buffer.from(s, 'utf8'); return Buffer.concat([varint(b.length), b]) }
function i32 (n) { const b = Buffer.alloc(4); b.writeInt32BE(n); return b }
function f64 (x) { const b = Buffer.alloc(8); b.writeDoubleBE(x); return b }
function f32 (x) { const b = Buffer.alloc(4); b.writeFloatBE(x); return b }

const NAMES = ['flashback:action/next_tick', 'flashback:action/game_packet', 'flashback:action/configuration_packet',
  'flashback:action/move_entities', 'flashback:action/create_local_player']
const ID = Object.fromEntries(NAMES.map((n, i) => [n.split('/')[1], i]))
const action = (id, payload = Buffer.alloc(0)) => Buffer.concat([varint(id), i32(payload.length), payload])
const game = (name, params) => action(ID.game_packet, play.createPacketBuffer({ name, params }))
const slot = (name, count = 1) => ({ itemCount: count, itemId: mc.itemsByName[name].id, addedComponentCount: 0, removedComponentCount: 0, components: [], removeComponents: [] })
function move (list) {
  const parts = [varint(1), str('minecraft:overworld'), varint(list.length)]
  for (const [id, x, y, z, yaw, pitch, og] of list) parts.push(varint(id), f64(x), f64(y), f64(z), f32(yaw), f32(pitch), f32(yaw), Buffer.from([og ? 1 : 0]))
  return action(ID.move_entities, Buffer.concat(parts))
}

const ME = 42; const DUMMY = 77; const WC = 90
const snapshot = Buffer.concat([
  action(ID.configuration_packet, conf.createPacketBuffer({ name: 'registry_data', params: { id: 'minecraft:damage_type', entries: [{ key: 'minecraft:generic' }, { key: 'minecraft:mace_smash' }, { key: 'minecraft:player_attack' }] } })),
  game('login', { entityId: ME, isHardcore: false, worldNames: ['minecraft:overworld'], maxPlayers: 20, viewDistance: 4, simulationDistance: 4, reducedDebugInfo: false, enableRespawnScreen: true, doLimitedCrafting: false, worldState: { dimension: 0, name: 'minecraft:overworld', hashedSeed: [0, 0], gamemode: 'survival', previousGamemode: 255, isDebug: false, isFlat: true, death: undefined, portalCooldown: 0, seaLevel: -63 }, enforcesSecureChat: false })
])
const lp = { x: 0, y: 0, z: 0 }
const body = Buffer.concat([
  game('spawn_entity', { entityId: DUMMY, objectUUID: '00000000-0000-0000-0000-000000000001', type: mc.entitiesByName.zombie.id, x: 0.5, y: -60, z: 0.5, velocity: lp, pitch: 0, yaw: 0, headPitch: 0, objectData: 0 }),
  game('entity_metadata', { entityId: DUMMY, metadata: [{ key: 9, type: 'float', value: 20 }] }),
  game('entity_equipment', { entityId: ME, equipments: [{ slot: 0, item: slot('netherite_spear') }] }),
  move([[ME, 0.5, -60, 6.5, 180, 0, true], [DUMMY, 0.5, -60, 0.5, 0, 0, true]]),
  action(ID.next_tick),
  // tick 1: throw a wind charge (swap to wc, spawn projectile), jump
  game('entity_equipment', { entityId: ME, equipments: [{ slot: 0, item: slot('wind_charge', 15) }] }),
  game('animation', { entityId: ME, animation: 0 }),
  game('spawn_entity', { entityId: WC, objectUUID: '00000000-0000-0000-0000-000000000002', type: mc.entitiesByName.wind_charge.id, x: 0.5, y: -58.5, z: 6.5, velocity: lp, pitch: 0, yaw: 0, headPitch: 0, objectData: ME }),
  move([[ME, 0.5, -59.6, 6.5, 180, 90, false]]),
  action(ID.next_tick),
  // tick 2: swap to mace and hit, dummy takes a smash and pops a totem
  game('entity_equipment', { entityId: ME, equipments: [{ slot: 0, item: slot('mace') }] }),
  game('animation', { entityId: ME, animation: 0 }),
  game('damage_event', { entityId: DUMMY, sourceTypeId: 1, sourceCauseId: ME + 1, sourceDirectId: ME + 1, sourcePosition: undefined }),
  game('entity_status', { entityId: DUMMY, entityStatus: 35 }),
  game('entity_metadata', { entityId: DUMMY, metadata: [{ key: 9, type: 'float', value: 1 }] }),
  move([[ME, 0.5, -57.0, 2.0, 180, 30, false]]),
  action(ID.next_tick)
])
const header = Buffer.concat([i32(MAGIC), varint(NAMES.length), ...NAMES.map(str), i32(snapshot.length)])
const chunk = Buffer.concat([header, snapshot, body])

const recs = []
const tr = new FightTracker(V, (r) => recs.push(r))
for (const a of iterActions(chunk)) tr.handle(a)

assert.strictEqual(tr.localId, ME)
assert.deepStrictEqual(tr.failures, {}, 'decode failures ' + JSON.stringify(tr.failures))
assert.strictEqual(recs.length, 3)
assert.strictEqual(recs[0].opp.present, true)
assert.strictEqual(recs[0].opp.health, 20)
assert.strictEqual(recs[0].self.held, 'netherite_spear')
assert.strictEqual(recs[1].ev.wcThrows, 1)
assert.strictEqual(recs[1].self.pitch, 90)
assert.deepStrictEqual(recs[2].ev.mainChanges, ['mace'])
assert.deepStrictEqual(recs[2].ev.oppDamageTypes, ['mace_smash'])
assert.strictEqual(recs[2].ev.oppPops, 1)
assert.strictEqual(recs[2].opp.health, 1)
if (process.argv[2]) require('fs').writeFileSync(process.argv[2], chunk)
console.log('flashback parser: all checks passed (' + recs.length + ' ticks)')
