import { useEffect, useReducer, useState } from 'react'
import './App.css'
import { type ModelInfo, fetchModels } from './api'
import { Board } from './Board'
import type { Arrow } from './chess'
import { AttentionPanel } from './AttentionPanel'
import { LensPanel } from './LensPanel'
import { MoveList } from './MoveList'
import { NeuronsPanel } from './NeuronsPanel'
import { NextMovePanel } from './NextMovePanel'
import { type Tab, middleBoard } from './overlay'
import { Tabs } from './Tabs'
import { type Color, gameReducer, isPlayersTurn } from './state'
import { TopBar } from './TopBar'
import { useAnalysis } from './useAnalysis'
import { useNeuron } from './useNeuron'

const START_FEN = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1'

export default function App() {
  const [models, setModels] = useState<ModelInfo[]>([])
  const [model, setModel] = useState<string | null>(null)
  const [modelsError, setModelsError] = useState<string | null>(null)
  const [game, dispatch] = useReducer(gameReducer, { moves: [], player: 'w', interventions: [] })
  const [playAs, setPlayAs] = useState<Color>('w')
  const [layer, setLayer] = useState(0)
  const [arrows, setArrows] = useState(true)
  const [tab, setTab] = useState<Tab>('neurons')
  const [head, setHead] = useState(0)
  const [selected, setSelected] = useState<{ layer: number; neuron: number } | null>(null)

  useEffect(() => {
    fetchModels()
      .then((ms) => {
        setModels(ms)
        const first = ms.find((m) => m.error === null)
        if (first) {
          setModel(first.name)
          setLayer(first.n_layers - 1)
        }
      })
      .catch((e: Error) => setModelsError(e.message))
  }, [])

  const info = models.find((m) => m.name === model)
  const nLayers = info?.n_layers ?? 0
  const { data, fresh, loading, error, retry } = useAnalysis(model, game.moves, game.interventions)
  const playersTurn = isPlayersTurn(game.moves, game.player)
  const neuron = useNeuron(model, game.moves, selected, game.interventions)

  // the model replies once the analysis of the current position is in
  useEffect(() => {
    if (!fresh || !data || playersTurn || !data.model_move || data.game_over) return
    const uci = data.model_move
    const atPly = game.moves.length
    const timer = setTimeout(() => dispatch({ type: 'modelPlay', uci, atPly }), 400)
    return () => clearTimeout(timer)
  }, [fresh, data, playersTurn, game.moves.length])

  function chooseModel(name: string) {
    setModel(name)
    const m = models.find((x) => x.name === name)
    if (m) setLayer((l) => Math.min(l, m.n_layers - 1))
    setSelected(null)
    setHead(0)
    dispatch({ type: 'setInterventions', interventions: [] })
  }

  const shown = data // the last good analysis stays on screen while the next one loads
  const fen = shown?.fen ?? START_FEN
  const interactive = fresh && playersTurn && !data?.game_over
  const arrowList: Arrow[] =
    arrows && shown && !shown.game_over
      ? shown.next_moves
          .filter((m) => m.legal)
          .slice(0, 3)
          .map((m) => ({ from: m.move.slice(0, 2), to: m.move.slice(2, 4), weight: m.p }))
      : []

  // the middle board and attention highlights describe the position `data` was computed for
  const dataMoves = shown ? game.moves.slice(0, shown.moves_san.length) : []
  const middle = shown
    ? middleBoard(tab, { analysis: shown, moves: dataMoves, layer, head, neuron: neuron.data, selected })
    : null
  const attnHighlight: Record<number, number> = {}
  if (tab === 'attention' && shown && layer >= 0) {
    shown.layers[layer]?.attention[head]?.weights.forEach((w, j) => {
      if (j > 0) attnHighlight[j - 1] = w
    })
  }

  let status = ''
  if (shown?.game_over && fresh) status = `Game over: ${shown.game_over}`
  else if (!model) status = ''
  else if (error) status = 'Waiting for the server'
  else if (playersTurn) status = fresh ? 'Your move' : 'Analysing…'
  else status = 'Model is thinking…'

  return (
    <div className="app">
      <TopBar
        models={models}
        model={model}
        onModel={chooseModel}
        layer={layer}
        nLayers={nLayers}
        onLayer={setLayer}
        arrows={arrows}
        onArrows={setArrows}
        playAs={playAs}
        onPlayAs={setPlayAs}
        onNewGame={() => dispatch({ type: 'newGame', player: playAs })}
        onUndo={() => dispatch({ type: 'undo' })}
        canUndo={game.moves.length > (game.player === 'w' ? 0 : 1)}
      />
      {(modelsError || error) && (
        <div className="banner">
          <span>{modelsError ?? error}</span>
          <button onClick={() => (modelsError ? window.location.reload() : retry())}>Retry</button>
        </div>
      )}
      <div className="columns">
        <section className="col">
          <div className="col-title">
            Game (you play {game.player === 'w' ? 'White' : 'Black'}) <span className="status">{status}</span>
            {loading && <span className="spinner" />}
          </div>
          <Board
            fen={fen}
            arrows={arrowList}
            flipped={game.player === 'b'}
            interactive={interactive}
            legalMoves={shown?.legal_moves ?? []}
            lastMove={fresh ? (game.moves.at(-1) ?? null) : null}
            onMove={(uci) => dispatch({ type: 'play', uci })}
          />
          <MoveList sans={shown?.moves_san ?? []} highlight={attnHighlight} />
          <NextMovePanel data={shown} />
        </section>
        <section className="col">
          <div className="col-title">{middle?.title ?? 'Inside the model'}</div>
          <Board fen={middle?.fen ?? fen} overlay={middle?.overlay} flipped={game.player === 'b'} />
          <div className="caption">{middle?.caption}</div>
        </section>
        <section className="col">
          <Tabs tab={tab} onTab={setTab} />
          {shown && tab === 'neurons' && (
            <NeuronsPanel
              analysis={shown}
              layer={layer}
              selected={selected}
              neuron={neuron.data}
              neuronError={neuron.error}
              interventions={game.interventions}
              onSelect={setSelected}
              onInterventions={(interventions) => dispatch({ type: 'setInterventions', interventions })}
            />
          )}
          {shown && tab === 'attention' && (
            <AttentionPanel analysis={shown} layer={layer} head={head} onHead={setHead} />
          )}
          {shown && tab === 'lens' && <LensPanel analysis={shown} layer={layer} onLayer={setLayer} />}
        </section>
      </div>
    </div>
  )
}
