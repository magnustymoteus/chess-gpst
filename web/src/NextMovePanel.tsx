import type { Analysis, MoveProb } from './api'

const pct = (p: number) => `${(100 * p).toFixed(p < 0.1 ? 1 : 0)}%`
const name = (m: MoveProb) => m.san ?? m.move

function Column({ title, moves, modelMove }: { title?: string; moves: MoveProb[]; modelMove: string | null }) {
  const max = Math.max(...moves.map((m) => m.p), 1e-9)
  return (
    <div className="nm-col">
      {title && <div className="lbl">{title}</div>}
      {moves.map((m) => (
        <div
          key={m.move}
          className={['nm-row', m.legal ? '' : 'illegal', m.move === modelMove ? 'chosen' : ''].join(' ')}
          title={m.legal ? m.move : `${m.move} is not legal here`}
        >
          <span className="nm-name">{name(m)}</span>
          <span className="nm-bar">
            <i style={{ width: `${(100 * m.p) / max}%` }} />
          </span>
          <span className="nm-p">{pct(m.p)}</span>
          {!m.legal && <span className="tag">illegal</span>}
        </div>
      ))}
    </div>
  )
}

export function NextMovePanel({ data }: { data: Analysis | null }) {
  if (!data) return null
  if (data.game_over) return <div className="panel">Game over: {data.game_over}</div>
  const intervened = data.next_moves_intervened
  return (
    <div className="panel">
      <div className="lbl">
        Next move, model's probabilities ({data.turn === 'w' ? 'White' : 'Black'} to move)
      </div>
      {intervened ? (
        <div className="nm-pair">
          <Column title="before" moves={data.next_moves} modelMove={null} />
          <Column title="after interventions" moves={intervened} modelMove={data.model_move} />
        </div>
      ) : (
        <Column moves={data.next_moves} modelMove={data.model_move} />
      )}
      {!data.raw_top1_legal && (
        <div className="warn">
          The model's top choice <code>{data.raw_top1}</code> is illegal; it plays its best legal move instead.
        </div>
      )}
    </div>
  )
}
