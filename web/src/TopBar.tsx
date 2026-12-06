import type { ModelInfo } from './api'
import type { Color } from './state'

type Props = {
  models: ModelInfo[]
  model: string | null
  onModel: (name: string) => void
  layer: number
  nLayers: number
  onLayer: (layer: number) => void
  arrows: boolean
  onArrows: (on: boolean) => void
  playAs: Color
  onPlayAs: (c: Color) => void
  onNewGame: () => void
  onUndo: () => void
  canUndo: boolean
}

export function TopBar(p: Props) {
  return (
    <div className="topbar">
      <label>
        model{' '}
        <select value={p.model ?? ''} onChange={(e) => p.onModel(e.target.value)}>
          {p.model === null && <option value="">(no checkpoints in runs/)</option>}
          {p.models.map((m) => (
            <option key={m.name} value={m.name} disabled={m.error !== null} title={m.error ?? describe(m)}>
              {m.name}
              {m.error ? ' (cannot load)' : ` · step ${m.step}`}
            </option>
          ))}
        </select>
      </label>
      <label title="not available yet">
        compare with{' '}
        <select disabled>
          <option>none</option>
        </select>
      </label>
      <span className="sep" />
      <label>
        layer{' '}
        <input
          type="range"
          min={-1}
          max={Math.max(0, p.nLayers - 1)}
          value={p.layer}
          onChange={(e) => p.onLayer(Number(e.target.value))}
        />{' '}
        <b className="layer-name">{p.layer < 0 ? 'embed' : p.layer}</b>
      </label>
      <label>
        <input type="checkbox" checked={p.arrows} onChange={(e) => p.onArrows(e.target.checked)} /> arrows
      </label>
      <span className="sep" />
      <label>
        play as{' '}
        <select value={p.playAs} onChange={(e) => p.onPlayAs(e.target.value as Color)}>
          <option value="w">White</option>
          <option value="b">Black</option>
        </select>
      </label>
      <button onClick={p.onNewGame}>New game</button>
      <button onClick={p.onUndo} disabled={!p.canUndo}>
        Undo
      </button>
    </div>
  )
}

function describe(m: ModelInfo): string {
  const sparse = m.final_density < 1 ? `, weight density ${m.final_density}` : ''
  return `d_model ${m.d_model}, ${m.n_layers} layers, ${m.n_heads} heads, act_frac ${m.act_frac}${sparse}`
}
