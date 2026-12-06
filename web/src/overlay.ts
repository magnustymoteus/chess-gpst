// What the middle ("inside the model") board shows for each tab.
import type { Analysis, NeuronInfo } from './api'
import type { Arrow, Overlay } from './chess'

export type Tab = 'neurons' | 'attention' | 'lens' | 'probe'

export const COLORS = { neurons: '#E4572E', attention: '#2E86AB', lens: '#3BA55C' } as const

export type MiddleContext = {
  analysis: Analysis
  moves: string[]
  layer: number
  head: number
  neuron: NeuronInfo | null
  selected: { layer: number; neuron: number } | null
}

export type MiddleBoard = { fen: string; overlay: Overlay; title: string; caption: string }

const EMPTY_FEN = '8/8/8/8/8/8/8/8'

/** Keep the strongest value per square (two moves can land on one square). */
function strongest(values: [string, number][]): Record<string, number> {
  const out: Record<string, number> = {}
  for (const [sq, v] of values) out[sq] = Math.max(out[sq] ?? 0, v)
  return out
}

function paint(values: Record<string, number>, color: string, scale: (v: number) => number): Overlay {
  const out: Overlay = {}
  for (const [sq, v] of Object.entries(values)) out[sq] = { color, alpha: scale(v) }
  return out
}

export function middleBoard(tab: Tab, ctx: MiddleContext): MiddleBoard {
  const { analysis, moves, layer, head, neuron, selected } = ctx
  const fen = analysis.fen
  const layerName = layer < 0 ? 'embed' : `layer ${layer}`

  switch (tab) {
    case 'neurons': {
      if (!selected || !neuron) return { fen, overlay: {}, title: 'Neurons', caption: 'select a neuron' }
      const vals = strongest(
        moves
          .map((m, i): [string, number] => [m.slice(2, 4), Math.abs(neuron.activations[i + 1] ?? 0)])
          .filter(([, v]) => v > 0),
      )
      const max = Math.max(...Object.values(vals), 0)
      return {
        fen,
        overlay: max > 0 ? paint(vals, COLORS.neurons, (v) => (0.85 * v) / max) : {},
        title: `Neuron L${selected.layer}.N${selected.neuron}`,
        caption: 'where this neuron fired (activation at each move)',
      }
    }
    case 'attention': {
      const info = layer >= 0 ? analysis.layers[layer]?.attention[head] : undefined
      if (!info) return { fen, overlay: {}, title: 'Attention', caption: 'pick a layer ≥ 0 with the slider' }
      // token j ≥ 1 is move j-1; token 0 (<bos>) has no square
      const vals = strongest(
        info.weights.slice(1).map((w, j): [string, number] => [moves[j]?.slice(2, 4) ?? '', w]).filter(([sq]) => sq),
      )
      return {
        fen,
        overlay: paint(vals, COLORS.attention, (v) => v),
        title: `Head L${layer}.H${head}`,
        caption: `attention from the last move, on the squares earlier moves landed on (start token ${pct(info.weights[0])})`,
      }
    }
    case 'lens': {
      const lens = layer < 0 ? analysis.lens_embed : (analysis.layers[layer]?.lens ?? [])
      const pMax = Math.max(...lens.map((m) => m.p), 1e-9)
      const vals = strongest(lens.flatMap((m): [string, number][] => [[m.move.slice(0, 2), m.p], [m.move.slice(2, 4), m.p]]))
      return {
        fen,
        overlay: paint(vals, COLORS.lens, (p) => (0.85 * p) / pMax),
        title: `Logit lens, ${layerName}`,
        caption: 'top 3 candidate moves read out at this layer (from and to squares)',
      }
    }
    case 'probe':
      return { fen: EMPTY_FEN, overlay: {}, title: 'Board probe', caption: 'needs trained probes' }
  }
}

export const pct = (p: number) => `${(100 * p).toFixed(p < 0.1 ? 1 : 0)}%`

/** Top-3 legal next moves as arrows; follows the interventions when there are any, like the model's play. */
export function nextMoveArrows(analysis: Analysis): Arrow[] {
  return (analysis.next_moves_intervened ?? analysis.next_moves)
    .filter((m) => m.legal)
    .slice(0, 3)
    .map((m) => ({ from: m.move.slice(0, 2), to: m.move.slice(2, 4), weight: m.p }))
}
