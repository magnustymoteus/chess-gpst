import type { Intervention, NeuronInfo } from './api'

export type Color = 'w' | 'b'
export type GameState = { moves: string[]; player: Color; interventions: Intervention[] }

export type Action =
  | { type: 'play'; uci: string }
  | { type: 'modelPlay'; uci: string; atPly: number }
  | { type: 'undo' }
  | { type: 'newGame'; player: Color }
  | { type: 'setInterventions'; interventions: Intervention[] }

/** White moves when an even number of plies has been played. */
export function isPlayersTurn(moves: string[], player: Color): boolean {
  return (moves.length % 2 === 0) === (player === 'w')
}

/** Take back to the player's previous turn (model reply + player's move). */
export function undoMoves(moves: string[], player: Color): string[] {
  const firstTurn = player === 'w' ? 0 : 1
  if (moves.length <= firstTurn) return moves
  const lastWasPlayers = !isPlayersTurn(moves, player) // the player moved last, model to reply
  const keep = Math.max(firstTurn, moves.length - (lastWasPlayers ? 1 : 2))
  return moves.slice(0, keep)
}

export function gameReducer(s: GameState, a: Action): GameState {
  switch (a.type) {
    case 'play':
      return isPlayersTurn(s.moves, s.player) ? { ...s, moves: [...s.moves, a.uci] } : s
    case 'modelPlay':
      if (s.moves.length !== a.atPly || isPlayersTurn(s.moves, s.player)) return s
      return { ...s, moves: [...s.moves, a.uci] }
    case 'undo': {
      const moves = undoMoves(s.moves, s.player)
      return moves === s.moves ? s : { ...s, moves }
    }
    case 'newGame':
      return { moves: [], player: a.player, interventions: [] }
    case 'setInterventions':
      return { ...s, interventions: a.interventions }
  }
}

/** Interventions to apply when reading one neuron's activations: all but its own, so an
 *  ablated neuron still shows what it would have done. */
export function othersInterventions(ivs: Intervention[], sel: { layer: number; neuron: number }): Intervention[] {
  return ivs.filter((iv) => !(iv.layer === sel.layer && iv.neuron === sel.neuron))
}

export type NeuronResult = { model: string; layer: number; neuron: number; data: NeuronInfo }

/** The last neuron result, but only if it is for this model and neuron (never show another neuron's data). */
export function sameNeuronData(
  got: NeuronResult | null,
  model: string,
  sel: { layer: number; neuron: number },
): NeuronInfo | null {
  return got && got.model === model && got.layer === sel.layer && got.neuron === sel.neuron ? got.data : null
}
