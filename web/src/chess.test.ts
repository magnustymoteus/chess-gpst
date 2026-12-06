import { expect, test } from 'vitest'
import { isPromotion, moveFor, parseFen, squareName, targetsFrom } from './chess'

test('parseFen start position', () => {
  const b = parseFen('rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1')
  expect(b[7][4]).toBe('K')
  expect(b[0][4]).toBe('k')
  expect(b[4][4]).toBeNull()
})
test('squareName', () => {
  expect(squareName(7, 4)).toBe('e1')
  expect(squareName(0, 0)).toBe('a8')
})
test('targetsFrom', () => {
  expect(targetsFrom('e2', ['e2e4', 'e2e3', 'g1f3'])).toEqual(['e3', 'e4'])
})
const promo = ['e7e8q', 'e7e8r', 'e7e8b', 'e7e8n']
test('moveFor promotes to queen by default', () => {
  expect(moveFor('e7', 'e8', promo)).toBe('e7e8q')
})
test('moveFor chosen promotion', () => {
  expect(moveFor('e7', 'e8', promo, 'n')).toBe('e7e8n')
})
test('moveFor illegal is null', () => {
  expect(moveFor('e2', 'e5', ['e2e4'])).toBeNull()
})
test('isPromotion', () => {
  expect(isPromotion('e7', 'e8', promo)).toBe(true)
  expect(isPromotion('e2', 'e4', ['e2e4'])).toBe(false)
})
