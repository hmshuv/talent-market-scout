import { useEffect, useRef, useState } from 'react'
import { Icon } from './WorkspaceNav'

// Draw directly into a decorative layer so animation never re-renders the workspace.
function paint(ctx: CanvasRenderingContext2D, w: number, h: number, time: number) {
  const span = Math.min(h * 0.34, 325, w * 0.48)
  ctx.clearRect(0, 0, w, h)
  ctx.lineWidth = 0.85
  function wave(x: number, k: number) {
    const level = 0.11 + 0.53 * Math.pow(Math.abs(2 * x - 1), 2.3)
    const sway =
      0.118 * Math.sin(8 * x + time * 0.21 + k * 1.6) +
      0.09 * Math.sin(12 * x - time * 0.15 - k * 1.8)
    return span * (level + sway + k * (0.42 + 0.23 * Math.cos(10 * x + time * 0.13)))
  }
  ctx.save()
  for (let edge = 0; edge < 2; edge++) {
    for (let j = 0; j < 19; j++) {
      const k = j / 18
      ctx.globalAlpha = 0.075 + 0.14 * Math.sin(k * Math.PI)
      ctx.beginPath()
      for (let x = 0; x < w + 8; x += 8) ctx.lineTo(x, wave(x / w, k))
      ctx.stroke()
    }
    for (let j = 0; j < 7; j++) {
      const u = (j * 0.146 + 0.034 + time * (0.005 + j * 0.0008)) % 1
      ctx.globalAlpha =
        (0.5 + 0.19 * Math.sin(j * 5 + time * 0.55)) * Math.min(1, u * 30, (1 - u) * 30)
      ctx.beginPath()
      ctx.arc(u * w, wave(u, ((j * 7 + 2) % 18) / 18), j % 2 ? 1.5 : 2.25, 0, 2 * Math.PI)
      ctx.fill()
    }
    ctx.translate(w, h)
    ctx.rotate(Math.PI)
  }
  ctx.restore()
}

export function Waves({ active }: { active: boolean }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const time = useRef(0)
  const [paused, setPaused] = useState(false)
  useEffect(() => {
    const motion = matchMedia('(prefers-reduced-motion: reduce)')
    function sync() {
      try {
        setPaused(motion.matches || localStorage.getItem('scout-motion') === 'paused')
      } catch {
        setPaused(motion.matches)
      }
    }
    sync()
    motion.addEventListener('change', sync)
    return () => motion.removeEventListener('change', sync)
  }, [])
  useEffect(() => {
    if (!active) return
    const node = canvas.current!
    const context = node.getContext('2d')
    if (!context) return
    const ctx = context
    let w = 0,
      h = 0,
      last = 0,
      frame = 0
    function tick(now: number) {
      // 25 fps is enough for this slow movement. Preserve phase across pauses.
      if (now - last >= 40) {
        if (last) time.current += Math.min(now - last, 100) / 1000
        last = now
        paint(ctx, w, h, time.current)
      }
      frame = requestAnimationFrame(tick)
    }
    function refresh() {
      cancelAnimationFrame(frame)
      last = 0
      if (document.hidden) return
      w = node.clientWidth
      h = node.clientHeight
      const ratio = Math.min(devicePixelRatio, 2)
      node.width = Math.round(w * ratio)
      node.height = Math.round(h * ratio)
      ctx.setTransform(ratio, 0, 0, ratio, 0, 0)
      ctx.strokeStyle = ctx.fillStyle = getComputedStyle(node).color
      paint(ctx, w, h, time.current)
      if (!paused) frame = requestAnimationFrame(tick)
    }
    const size = new ResizeObserver(refresh)
    size.observe(node)
    const theme = new MutationObserver(refresh)
    theme.observe(document.documentElement, { attributeFilter: ['data-theme'] })
    const dark = matchMedia('(prefers-color-scheme: dark)')
    dark.addEventListener('change', refresh)
    document.addEventListener('visibilitychange', refresh)
    return () => {
      cancelAnimationFrame(frame)
      size.disconnect()
      theme.disconnect()
      dark.removeEventListener('change', refresh)
      document.removeEventListener('visibilitychange', refresh)
    }
  }, [paused, active])
  const label = paused ? 'Play background motion' : 'Pause background motion'
  return (
    <>
      <canvas className="waves" ref={canvas} aria-hidden="true" />
      <button
        hidden={!active}
        aria-label={label}
        title={label}
        onClick={() => {
          setPaused(!paused)
          try {
            localStorage.setItem('scout-motion', paused ? 'playing' : 'paused')
          } catch {
            /* Session only. */
          }
        }}
      >
        <Icon name={paused ? 'play' : 'pause'} />
      </button>
    </>
  )
}
