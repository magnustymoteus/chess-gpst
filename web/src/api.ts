// Types mirror the JSON from src/mechinterp/viewer/{analysis,server}.py exactly.

export type MoveProb = { move: string; san: string | null; p: number; legal: boolean }
export type HeadAttention = { head: number; weights: number[]; sharpness: number }
export type LayerInfo = {
  top_neurons: { neuron: number; act: number }[]
  attention: HeadAttention[]
  lens: MoveProb[]
}
export type Analysis = {
  fen: string
  turn: 'w' | 'b'
  legal_moves: string[]
  game_over: string | null
  moves_san: string[]
  model_move: string | null
  raw_top1: string
  raw_top1_legal: boolean
  next_moves: MoveProb[]
  next_moves_intervened: MoveProb[] | null
  layers: LayerInfo[]
  lens_embed: MoveProb[]
}
export type NeuronInfo = {
  activations: number[]
  pushes_up: { move: string; w: number }[]
  pushes_down: { move: string; w: number }[]
}
export type Intervention = { layer: number; neuron: number; scale: number }
export type ModelInfo = {
  name: string
  step: number
  d_model: number
  n_layers: number
  n_heads: number
  act_frac: number
  final_density: number
  error: string | null
}

export class ApiError extends Error {
  constructor(message: string) {
    super(message)
    this.name = 'ApiError'
  }
}

async function request<T>(url: string, body?: unknown): Promise<T> {
  let res: Response
  try {
    res = await fetch(
      url,
      body === undefined
        ? undefined
        : { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) },
    )
  } catch {
    throw new ApiError('server not reachable — is `python -m mechinterp.viewer` running?')
  }
  if (!res.ok) {
    let detail = `HTTP ${res.status}`
    try {
      const data = await res.json()
      if (typeof data?.detail === 'string') detail = data.detail
    } catch {
      /* body was not JSON */
    }
    throw new ApiError(detail)
  }
  return (await res.json()) as T
}

export const fetchModels = () => request<ModelInfo[]>('/api/models')

export const analyze = (body: { model: string; moves: string[]; interventions: Intervention[] }) =>
  request<Analysis>('/api/analyze', body)

export const neuronInfo = (body: {
  model: string
  moves: string[]
  layer: number
  neuron: number
  interventions: Intervention[]
}) => request<NeuronInfo>('/api/neuron', body)
