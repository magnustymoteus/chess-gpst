import { useState } from 'react'
import './Board.css'
import {
  type Arrow,
  type Overlay,
  type Piece,
  type Promo,
  isPromotion,
  moveFor,
  parseFen,
  squareCoords,
  squareName,
  targetsFrom,
} from './chess'

const GLYPH: Record<string, string> = { k: '♚', q: '♛', r: '♜', b: '♝', n: '♞', p: '♟' }
const PROMOS: Promo[] = ['q', 'r', 'b', 'n']

export function hexToRgba(hex: string, alpha: number): string {
  const n = parseInt(hex.slice(1), 16)
  return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${alpha})`
}

type Props = {
  fen: string
  overlay?: Overlay
  fade?: Record<string, number>
  arrows?: Arrow[]
  flipped?: boolean
  interactive?: boolean
  legalMoves?: string[]
  lastMove?: string | null
  onMove?: (uci: string) => void
}

export function Board({
  fen,
  overlay = {},
  fade = {},
  arrows = [],
  flipped = false,
  interactive = false,
  legalMoves = [],
  lastMove = null,
  onMove,
}: Props) {
  const [selected, setSelected] = useState<string | null>(null)
  const [promoting, setPromoting] = useState<{ from: string; to: string } | null>(null)
  const board = parseFen(fen)
  const sel = interactive ? selected : null
  const targets = sel ? targetsFrom(sel, legalMoves) : []
  const movable = new Set(legalMoves.map((m) => m.slice(0, 2)))

  const order = [0, 1, 2, 3, 4, 5, 6, 7]
  const rows = flipped ? [...order].reverse() : order
  const cols = flipped ? [...order].reverse() : order

  function click(square: string) {
    if (!interactive) return
    setPromoting(null)
    if (sel && targets.includes(square)) {
      if (isPromotion(sel, square, legalMoves)) {
        setPromoting({ from: sel, to: square })
        return
      }
      const uci = moveFor(sel, square, legalMoves)
      setSelected(null)
      if (uci) onMove?.(uci)
      return
    }
    setSelected(movable.has(square) && square !== sel ? square : null)
  }

  function promote(p: Promo) {
    if (!promoting) return
    const uci = moveFor(promoting.from, promoting.to, legalMoves, p)
    setPromoting(null)
    setSelected(null)
    if (uci) onMove?.(uci)
  }

  // screen position (0..7) of a square, honouring flip
  const pos = (square: string) => {
    const [r, c] = squareCoords(square)
    return flipped ? [7 - r, 7 - c] : [r, c]
  }

  return (
    <div className="board">
      {rows.map((r) =>
        cols.map((c) => {
          const sq = squareName(r, c)
          const piece: Piece | null = board[r]?.[c] ?? null
          const o = overlay[sq]
          const classes = ['sq', (r + c) % 2 === 0 ? 'light' : 'dark']
          if (sq === sel) classes.push('selected')
          if (lastMove && (lastMove.slice(0, 2) === sq || lastMove.slice(2, 4) === sq)) classes.push('last')
          if (interactive && movable.has(sq)) classes.push('movable')
          return (
            <div key={sq} data-square={sq} className={classes.join(' ')} onClick={() => click(sq)}>
              {o && o.alpha > 0 && <div className="tint" style={{ background: hexToRgba(o.color, o.alpha) }} />}
              {targets.includes(sq) && <div className={piece ? 'target capture' : 'target'} />}
              {piece && (
                <span
                  className={piece === piece.toUpperCase() ? 'piece white' : 'piece black'}
                  style={fade[sq] !== undefined ? { opacity: fade[sq] } : undefined}
                >
                  {GLYPH[piece.toLowerCase()]}
                </span>
              )}
              {c === (flipped ? 7 : 0) && <span className="coord rank">{sq[1]}</span>}
              {r === (flipped ? 0 : 7) && <span className="coord file">{sq[0]}</span>}
            </div>
          )
        }),
      )}
      {arrows.length > 0 && (
        <svg className="arrows" viewBox="0 0 8 8">
          <defs>
            <marker id="arrowhead" markerUnits="userSpaceOnUse" markerWidth="0.42" markerHeight="0.42" refX="0.12" refY="0.21" orient="auto">
              <path d="M0,0 L0.42,0.21 L0,0.42 z" fill="#1f7a3a" />
            </marker>
          </defs>
          {arrows.map((a, i) => {
            const [r1, c1] = pos(a.from)
            const [r2, c2] = pos(a.to)
            // stop short of the target centre so the head ends on it
            const len = Math.hypot(c2 - c1, r2 - r1) || 1
            const x2 = c2 + 0.5 - ((c2 - c1) / len) * 0.3
            const y2 = r2 + 0.5 - ((r2 - r1) / len) * 0.3
            return (
              <line
                key={i}
                x1={c1 + 0.5}
                y1={r1 + 0.5}
                x2={x2}
                y2={y2}
                stroke="#1f7a3a"
                strokeWidth={0.06 + 0.16 * a.weight}
                strokeLinecap="round"
                opacity={0.45 + 0.5 * a.weight}
                markerEnd="url(#arrowhead)"
              />
            )
          })}
        </svg>
      )}
      {promoting && (
        <div className="promo">
          {PROMOS.map((p) => {
            const white = promoting.to[1] === '8'
            return (
              <button key={p} onClick={() => promote(p)} title={p === 'q' ? 'queen' : p}>
                <span className={white ? 'piece white' : 'piece black'}>{GLYPH[p]}</span>
              </button>
            )
          })}
        </div>
      )}
    </div>
  )
}
