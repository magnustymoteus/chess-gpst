import { useEffect, useRef, useState } from 'react'
import { type Analysis, type Intervention, analyze } from './api'

export type AnalysisRequest = { model: string; moves: string[]; interventions: Intervention[] }

type Result = {
  data: Analysis | null
  /** the request `data` answers; compare with the current one before acting on it */
  request: AnalysisRequest | null
  error: string | null
  loading: boolean
  /** true when `data` answers exactly the current model, moves and interventions */
  fresh: boolean
  /** ask again for the current position (after an error) */
  retry: () => void
}

const keyOf = (r: AnalysisRequest) => JSON.stringify(r)

/** Debounced analysis of the current game; responses for an outdated request are dropped. */
export function useAnalysis(model: string | null, moves: string[], interventions: Intervention[]): Result {
  const current: AnalysisRequest | null = model ? { model, moves, interventions } : null
  const key = current ? keyOf(current) : null
  const [got, setGot] = useState<{ data: Analysis | null; request: AnalysisRequest | null; key: string | null }>({
    data: null,
    request: null,
    key: null,
  })
  const [failed, setFailed] = useState<{ key: string; error: string } | null>(null)
  const [attempt, setAttempt] = useState(0)
  const latest = useRef(key)
  latest.current = key

  useEffect(() => {
    if (!current || !key) return
    const req = current
    const timer = setTimeout(() => {
      analyze(req)
        .then((data) => {
          if (latest.current !== key) return
          setGot({ data, request: req, key })
          setFailed(null)
        })
        .catch((e: unknown) => {
          if (latest.current !== key) return
          setFailed({ key, error: e instanceof Error ? e.message : String(e) })
        })
    }, 100)
    return () => clearTimeout(timer)
    // `key` captures model, moves and interventions
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, attempt])

  const fresh = key !== null && got.key === key
  return {
    data: got.data,
    request: got.request,
    error: failed && failed.key === key ? failed.error : null,
    loading: key !== null && !fresh && failed?.key !== key,
    fresh,
    retry: () => {
      setFailed(null)
      setAttempt((n) => n + 1)
    },
  }
}
