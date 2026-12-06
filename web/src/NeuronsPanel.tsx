import type { Analysis, Intervention, NeuronInfo } from './api'
import { COLORS } from './overlay'

type Props = {
  analysis: Analysis
  layer: number
  selected: { layer: number; neuron: number } | null
  neuron: NeuronInfo | null
  neuronError: string | null
  interventions: Intervention[]
  onSelect: (s: { layer: number; neuron: number } | null) => void
  onInterventions: (ivs: Intervention[]) => void
}

const fmt = (v: number) => (Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(2))

export function NeuronsPanel(p: Props) {
  const top = p.layer >= 0 ? (p.analysis.layers[p.layer]?.top_neurons ?? []) : []
  const maxAct = Math.max(...top.map((t) => Math.abs(t.act)), 1e-9)
  const sel = p.selected
  const isSel = (n: number) => sel?.layer === p.layer && sel.neuron === n

  function intervene(scale: number) {
    if (!sel) return
    const rest = p.interventions.filter((iv) => !(iv.layer === sel.layer && iv.neuron === sel.neuron))
    p.onInterventions([...rest, { layer: sel.layer, neuron: sel.neuron, scale }])
  }

  return (
    <div className="panel tabpanel">
      {p.layer < 0 ? (
        <div className="muted">Neurons live in layers 0 and up; move the layer slider.</div>
      ) : (
        <>
          <div className="lbl">Top neurons at this move (layer {p.layer}), by |activation|</div>
          <div className="neuron-list">
            {top.map((t) => (
              <div
                key={t.neuron}
                className={isSel(t.neuron) ? 'nrow sel' : 'nrow'}
                onClick={() => p.onSelect(isSel(t.neuron) ? null : { layer: p.layer, neuron: t.neuron })}
              >
                <span className="nname">
                  L{p.layer}.N{t.neuron}
                </span>
                <span className="nm-bar">
                  <i style={{ width: `${(100 * Math.abs(t.act)) / maxAct}%`, background: COLORS.neurons }} />
                </span>
                <span className="nm-p">{fmt(t.act)}</span>
              </div>
            ))}
          </div>
        </>
      )}

      {sel && (
        <>
          <div className="lbl">
            L{sel.layer}.N{sel.neuron}: activation at each move
            {p.interventions.some((iv) => iv.layer === sel.layer && iv.neuron === sel.neuron) && ' (before its own intervention)'}
          </div>
          {p.neuronError && <div className="warn">{p.neuronError}</div>}
          {p.neuron && <Spark values={p.neuron.activations} sans={p.analysis.moves_san} />}
          {p.neuron && (
            <>
              <div className="lbl">What it pushes: direct effect (approximate)</div>
              <div className="pushes">
                <span>
                  ↑ {p.neuron.pushes_up.map((x) => <code key={x.move} title={x.w.toFixed(3)}>{x.move}</code>)}
                </span>
                <span>
                  ↓ {p.neuron.pushes_down.map((x) => <code key={x.move} title={x.w.toFixed(3)}>{x.move}</code>)}
                </span>
              </div>
              <div className="muted small">
                Its output weights read straight through the unembedding; ignores later layers.
              </div>
            </>
          )}
          <div className="buttons">
            <button onClick={() => intervene(0)}>ablate</button>
            <button onClick={() => intervene(2)}>boost ×2</button>
          </div>
        </>
      )}

      {p.interventions.length > 0 && (
        <>
          <div className="lbl">Active interventions (affect the model's moves)</div>
          <div className="ivs">
            {p.interventions.map((iv) => (
              <span key={`${iv.layer}.${iv.neuron}`} className="iv">
                L{iv.layer}.N{iv.neuron} ×{iv.scale}
                <button
                  className="x"
                  title="remove"
                  onClick={() => p.onInterventions(p.interventions.filter((x) => x !== iv))}
                >
                  ×
                </button>
              </span>
            ))}
            <button onClick={() => p.onInterventions([])}>clear</button>
          </div>
        </>
      )}
      <div className="muted small note">
        Activations show what a neuron correlates with; ablating it is the causal check.
      </div>
    </div>
  )
}

function Spark({ values, sans }: { values: number[]; sans: string[] }) {
  const max = Math.max(...values.map(Math.abs), 1e-9)
  return (
    <div className="spark">
      {values.map((v, i) => (
        <i
          key={i}
          title={`${i === 0 ? 'start' : sans[i - 1]}: ${fmt(v)}`}
          style={{
            height: `${Math.max(2, (100 * Math.abs(v)) / max)}%`,
            background: v >= 0 ? COLORS.neurons : '#999',
            outline: i === values.length - 1 ? '1px solid #222' : undefined,
          }}
        />
      ))}
    </div>
  )
}
