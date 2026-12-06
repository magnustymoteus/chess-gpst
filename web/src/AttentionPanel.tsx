import type { Analysis } from './api'
import { COLORS, pct } from './overlay'
import { hexToRgba } from './Board'

type Props = { analysis: Analysis; layer: number; head: number; onHead: (h: number) => void }

export function AttentionPanel({ analysis, layer, head, onHead }: Props) {
  if (layer < 0) return <div className="panel tabpanel muted">Attention lives in layers 0 and up; move the layer slider.</div>
  const heads = analysis.layers[layer]?.attention ?? []
  const info = heads[head]
  const tokens = info
    ? info.weights
        .map((w, j) => ({ w, j, name: j === 0 ? 'start' : `${Math.ceil(j / 2)}${j % 2 ? '.' : '…'}${analysis.moves_san[j - 1]}` }))
        .sort((a, b) => b.w - a.w)
        .slice(0, 8)
    : []
  return (
    <div className="panel tabpanel">
      <div className="lbl">Heads in layer {layer} (colour = how focused; click one)</div>
      <div className="heads">
        {heads.map((h) => (
          <button
            key={h.head}
            className={h.head === head ? 'head sel' : 'head'}
            style={{ background: hexToRgba(COLORS.attention, 0.1 + 0.9 * h.sharpness), color: h.sharpness > 0.5 ? '#fff' : '#222' }}
            title={`focus ${h.sharpness.toFixed(2)} (1 − entropy / max entropy)`}
            onClick={() => onHead(h.head)}
          >
            {layer}.{h.head}
          </button>
        ))}
      </div>
      {info && (
        <>
          <div className="lbl">
            Head {layer}.{head}: what the last move attends to
          </div>
          {tokens.map((t) => (
            <div key={t.j} className="nm-row">
              <span className="nm-name">{t.name}</span>
              <span className="nm-bar">
                <i style={{ width: `${100 * t.w}%`, background: COLORS.attention }} />
              </span>
              <span className="nm-p">{pct(t.w)}</span>
              <span />
            </div>
          ))}
          <div className="muted small note">Also shown in blue on the move list and on the squares those moves landed on.</div>
        </>
      )}
    </div>
  )
}
