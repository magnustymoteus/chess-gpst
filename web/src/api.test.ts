import { afterEach, expect, test, vi } from 'vitest'
import { ApiError, analyze } from './api'

afterEach(() => vi.unstubAllGlobals())

test('analyze posts JSON to /api/analyze', async () => {
  const fetchMock = vi.fn().mockResolvedValue({ ok: true, json: async () => ({ fen: 'x' }) })
  vi.stubGlobal('fetch', fetchMock)
  const body = { model: 'dense-512', moves: ['e2e4'], interventions: [] }
  expect(await analyze(body)).toEqual({ fen: 'x' })
  expect(fetchMock).toHaveBeenCalledWith(
    '/api/analyze',
    expect.objectContaining({ method: 'POST', body: JSON.stringify(body) }),
  )
})

test('non-200 throws ApiError with server detail', async () => {
  vi.stubGlobal(
    'fetch',
    vi.fn().mockResolvedValue({ ok: false, status: 400, json: async () => ({ detail: 'illegal move e2e5' }) }),
  )
  await expect(analyze({ model: 'm', moves: ['e2e5'], interventions: [] })).rejects.toThrow(
    new ApiError('illegal move e2e5'),
  )
})
