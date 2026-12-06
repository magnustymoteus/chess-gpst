import { expect, test } from 'vitest'
import type { Analysis } from './api'
import { middleBoard, nextMoveArrows } from './overlay'

const mp = (move: string, p: number) => ({ move, san: null, p, legal: true })
const lens = [mp('g8f6', 0.4), mp('b8c6', 0.2), mp('d7d5', 0.1)]
const analysis: Analysis = {
  fen: '8/8/8/8/8/8/8/8 w - - 0 1',
  turn: 'w',
  legal_moves: [],
  game_over: null,
  moves_san: ['e4', 'e5'],
  model_move: null,
  raw_top1: 'g8f6',
  raw_top1_legal: true,
  next_moves: [],
  next_moves_intervened: null,
  lens_embed: lens,
  layers: [{ top_neurons: [], attention: [{ head: 0, weights: [0.1, 0.7, 0.2], sharpness: 0.3 }], lens }],
}
const moves = ['e2e4', 'e7e5']

test('neurons overlay paints destination squares by activation', () => {
  const r = middleBoard('neurons', {
    analysis, moves, layer: 0, head: 0, selected: { layer: 0, neuron: 5 },
    neuron: { activations: [0, 1, 0.5], pushes_up: [], pushes_down: [] },
  })
  expect(r.overlay.e4.alpha).toBeCloseTo(0.85)
  expect(r.overlay.e5.alpha).toBeCloseTo(0.425)
  expect(r.title).toBe('Neuron L0.N5')
})
test('neurons without selection has no overlay', () => {
  const r = middleBoard('neurons', { analysis, moves, layer: 0, head: 0, selected: null, neuron: null })
  expect(r.overlay).toEqual({})
  expect(r.caption).toBe('select a neuron')
})
test("attention overlay uses the head's weights per move", () => {
  const r = middleBoard('attention', { analysis, moves, layer: 0, head: 0, selected: null, neuron: null })
  expect(r.overlay.e4.alpha).toBeCloseTo(0.7)
  expect(r.overlay.e5.alpha).toBeCloseTo(0.2)
})
test('lens overlay marks from and to squares', () => {
  const r = middleBoard('lens', { analysis, moves, layer: -1, head: 0, selected: null, neuron: null })
  expect(Object.keys(r.overlay)).toEqual(expect.arrayContaining(['g8', 'f6', 'b8', 'c6', 'd7', 'd5']))
  expect(r.overlay.f6.alpha).toBeCloseTo(0.85)
})
test('probe tab is an empty board', () => {
  expect(middleBoard('probe', { analysis, moves, layer: 0, head: 0, selected: null, neuron: null }).fen).toBe(
    '8/8/8/8/8/8/8/8',
  )
})

test('arrows follow the intervened probabilities when there are interventions', () => {
  const a = { ...analysis, next_moves: [mp('e2e4', 0.5)], next_moves_intervened: [mp('d2d4', 0.6), { ...mp('a1a8', 0.2), legal: false }] }
  expect(nextMoveArrows(a)).toEqual([{ from: 'd2', to: 'd4', weight: 0.6 }])
  expect(nextMoveArrows({ ...a, next_moves_intervened: null })).toEqual([{ from: 'e2', to: 'e4', weight: 0.5 }])
})
