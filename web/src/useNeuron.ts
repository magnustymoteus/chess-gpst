import { useEffect, useRef, useState } from 'react'
import { type Intervention, type NeuronInfo, neuronInfo } from './api'
import { type NeuronResult, othersInterventions, sameNeuronData } from './state'

/** Activation history and direct effect of one selected neuron; outdated responses are dropped. */
export function useNeuron(
  model: string | null,
  moves: string[],
  selected: { layer: number; neuron: number } | null,
  allInterventions: Intervention[],
): { data: NeuronInfo | null; error: string | null } {
  const interventions = selected ? othersInterventions(allInterventions, selected) : []
  const key = model && selected ? JSON.stringify({ model, moves, selected, interventions }) : null
  const [got, setGot] = useState<NeuronResult | null>(null)
  const [error, setError] = useState<{ key: string; msg: string } | null>(null)
  const latest = useRef(key)
  latest.current = key

  useEffect(() => {
    if (!key || !model || !selected) return
    const body = { model, moves, layer: selected.layer, neuron: selected.neuron, interventions }
    const timer = setTimeout(() => {
      neuronInfo(body)
        .then((data) => latest.current === key && setGot({ model, layer: selected.layer, neuron: selected.neuron, data }))
        .catch((e: Error) => latest.current === key && setError({ key, msg: e.message }))
    }, 100)
    return () => clearTimeout(timer)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key])

  if (!key || !model || !selected) return { data: null, error: null }
  // keep showing the last result for the same neuron while the next one loads
  return { data: sameNeuronData(got, model, selected), error: error?.key === key ? error.msg : null }
}
