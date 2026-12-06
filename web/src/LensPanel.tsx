import type { Analysis, MoveProb } from './api'
import { pct } from './overlay'

type Props = { analysis: Analysis; layer: number; onLayer: (l: number) => void }

export function LensPanel({ analysis, layer, onLayer }: Props) {
  const rows: { l: number; name: string; lens: MoveProb[] }[] = [
    { l: -1, name: 'embed', lens: analysis.lens_embed },
    ...analysis.layers.map((x, i) => ({ l: i, name: `layer ${i}`, lens: x.lens })),
  ]
  return (
    <div className="panel tabpanel">
      <div className="lbl">Best guess for the next move, read out after each layer</div>
      <table className="lens">
        <tbody>
          {rows.map((r) => (
            <tr key={r.l} className={r.l === layer ? 'sel' : ''} onClick={() => onLayer(r.l)}>
              <td>{r.name}</td>
              {r.lens.map((m, k) => (
                <td key={k} className={m.legal ? (k === 0 ? 'top' : '') : 'illegal'} title={m.legal ? m.move : `${m.move}: illegal here`}>
                  {m.san ?? m.move} <span className="muted">{pct(m.p)}</span>
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <div className="muted small note">
        Each layer's residual stream through the final norm and unembedding. Shows where the model "decides"; the
        middle board marks the candidate moves. Grey = illegal.
      </div>
    </div>
  )
}
