'use strict'
// Precise 20 Hz physics clock for Mineflayer.
//
// Mineflayer drives physics with setInterval(doPhysics, 50). On Windows, timers round up to the
// 15.6 ms system tick, so that interval really fires every 62.5 ms and Mineflayer runs two
// physics ticks back to back every fourth call to catch up. Agent actions then land late on
// about 20% of ticks. This module:
//   1. asks Windows for 1 ms timer resolution (timeBeginPeriod) and opts the process out of
//      power throttling that ignores such requests, using koffi if it is installed;
//   2. replaces 50 ms setInterval calls with a scheduler that sleeps most of the gap with
//      setTimeout and then waits out the last few milliseconds with setImmediate, keeping a
//      drift-free 50 ms cadence. The margin is large enough to absorb coarse timers if (1) fails.

const { performance } = require('perf_hooks')

let marginMs = 17 // safe for a 15.6 ms timer; lowered to 3 ms once 1 ms resolution is granted
let SPEED = 1     // game-speed multiplier: >1 runs the physics clock faster (server must use /tick rate 20*SPEED)
// All precise intervals share one time grid, so every bot in this process ticks at the same instant
// and Python can answer all arenas before any of them ticks again.
const EPOCH = performance.now()
function nextGridPoint (now, ms) { return EPOCH + Math.ceil((now - EPOCH + 1e-3) / ms) * ms }

function raiseWindowsTimerResolution () {
  if (process.platform !== 'win32') { marginMs = 3; return 'not windows' }
  let koffi
  try { koffi = require('koffi') } catch (e) { return 'koffi not installed (run npm install in bridge/); using a 17 ms spin margin' }
  try {
    const winmm = koffi.load('winmm.dll')
    const timeBeginPeriod = winmm.func('unsigned int __stdcall timeBeginPeriod(unsigned int uPeriod)')
    const rc = timeBeginPeriod(1)
    let throttle = 'n/a'
    try {
      const k32 = koffi.load('kernel32.dll')
      const State = koffi.struct('PROCESS_POWER_THROTTLING_STATE', { Version: 'uint32', ControlMask: 'uint32', StateMask: 'uint32' })
      const GetCurrentProcess = k32.func('void * __stdcall GetCurrentProcess()')
      const SetProcessInformation = k32.func('int __stdcall SetProcessInformation(void *hProcess, int cls, _Inout_ PROCESS_POWER_THROTTLING_STATE *info, uint32 size)')
      // ProcessPowerThrottling = 4; PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION = 0x4; StateMask 0 = honour requests
      const ok = SetProcessInformation(GetCurrentProcess(), 4, { Version: 1, ControlMask: 0x4, StateMask: 0 }, 12)
      throttle = ok ? 'off' : 'unchanged'
    } catch (e) { throttle = 'unchanged (' + e.message + ')' }
    if (rc === 0) marginMs = 3
    return `timeBeginPeriod(1) ${rc === 0 ? 'granted' : 'refused (' + rc + ')'}; timer-resolution throttling ${throttle}`
  } catch (e) {
    return 'could not raise timer resolution: ' + e.message
  }
}

function preciseInterval (fn, ms) {
  const handle = { __precise: true, stopped: false }
  handle.ref = handle.unref = handle.refresh = () => handle
  handle.hasRef = () => true
  let next = nextGridPoint(performance.now() + ms / 2, ms)
  function loop () {
    if (handle.stopped) return
    const now = performance.now()
    const left = next - now          // in (possibly sped-up) clock ms
    const leftReal = left / SPEED    // in wall-clock ms
    if (leftReal > marginMs) { setTimeout(loop, leftReal - marginMs); return }
    if (left > 0) { setImmediate(loop); return }
    next += ms
    if (now - next > 4 * ms) next = nextGridPoint(now, ms) // fell far behind (e.g. a GC pause): resync on the grid
    try { fn() } finally { loop() }
  }
  setTimeout(loop, Math.max(0, (next - performance.now()) / SPEED - marginMs))
  return handle
}

function installPreciseClock (periodMs = 50, speed = 1) {
  const status = raiseWindowsTimerResolution()
  SPEED = speed > 0 ? speed : 1
  if (SPEED !== 1) {
    // Mineflayer's physics accumulates performance.now() deltas, so a faster clock means faster ticks.
    const realNow = performance.now.bind(performance)
    const t0 = realNow()
    const fast = () => t0 + (realNow() - t0) * SPEED
    performance.now = fast
    if (globalThis.performance && globalThis.performance !== performance) globalThis.performance.now = fast
  }
  const realSetInterval = global.setInterval
  const realClearInterval = global.clearInterval
  global.setInterval = function (fn, ms, ...args) {
    if (ms === periodMs && args.length === 0 && typeof fn === 'function') return preciseInterval(fn, ms)
    return realSetInterval(fn, ms, ...args)
  }
  global.clearInterval = function (h) {
    if (h && h.__precise) { h.stopped = true; return }
    return realClearInterval(h)
  }
  return `${status}; precise ${periodMs} ms clock installed (margin ${marginMs} ms, game speed x${SPEED})`
}

module.exports = { installPreciseClock, preciseInterval }
