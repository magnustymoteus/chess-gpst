import { expect, test } from 'vitest'
import { gameReducer, isPlayersTurn, othersInterventions, sameNeuronData, undoMoves } from './state'

test('isPlayersTurn', () => {
  expect(isPlayersTurn([], 'w')).toBe(true)
  expect(isPlayersTurn([], 'b')).toBe(false)
  expect(isPlayersTurn(['e2e4'], 'b')).toBe(true)
})
test("undo removes the model reply and the player's move", () => {
  expect(undoMoves(['e2e4', 'e7e5', 'g1f3', 'b8c6'], 'w')).toEqual(['e2e4', 'e7e5'])
  expect(undoMoves(['e2e4', 'e7e5', 'g1f3'], 'b')).toEqual(['e2e4'])
})
test("undo after the player's game-ending move removes one", () => {
  expect(undoMoves(['f2f3', 'e7e5', 'g2g4', 'd8h4'], 'b')).toEqual(['f2f3', 'e7e5', 'g2g4'])
})
test("undo never goes before the player's first turn", () => {
  expect(undoMoves(['e2e4'], 'b')).toEqual(['e2e4'])
  expect(undoMoves([], 'w')).toEqual([])
})
test('ignores stale model reply', () => {
  const s = { moves: ['e2e4', 'e7e5'], player: 'b' as const, interventions: [] }
  expect(gameReducer(s, { type: 'modelPlay', uci: 'g1f3', atPly: 1 })).toBe(s)
  expect(gameReducer(s, { type: 'modelPlay', uci: 'g1f3', atPly: 2 }).moves).toEqual(['e2e4', 'e7e5', 'g1f3'])
})
test('newGame resets moves and interventions', () => {
  const s = { moves: ['e2e4'], player: 'w' as const, interventions: [{ layer: 0, neuron: 1, scale: 0 }] }
  expect(gameReducer(s, { type: 'newGame', player: 'b' })).toEqual({ moves: [], player: 'b', interventions: [] })
})

test("a neuron's own intervention is left out when reading its activations", () => {
  const ivs = [
    { layer: 4, neuron: 725, scale: 0 },
    { layer: 2, neuron: 9, scale: 2 },
  ]
  expect(othersInterventions(ivs, { layer: 4, neuron: 725 })).toEqual([{ layer: 2, neuron: 9, scale: 2 }])
  expect(othersInterventions(ivs, { layer: 3, neuron: 725 })).toEqual(ivs)
})

test("a neuron's previous data is reused only for the same model and neuron", () => {
  const data = { activations: [1], pushes_up: [], pushes_down: [] }
  const got = { model: 'm', layer: 3, neuron: 417, data }
  expect(sameNeuronData(got, 'm', { layer: 3, neuron: 417 })).toBe(data)
  expect(sameNeuronData(got, 'm', { layer: 3, neuron: 12 })).toBeNull()
  expect(sameNeuronData(got, 'other', { layer: 3, neuron: 417 })).toBeNull()
  expect(sameNeuronData(null, 'm', { layer: 3, neuron: 417 })).toBeNull()
})
