type Props = {
  sans: string[]
  /** ply index → strength 0..1, drawn in blue (attention) */
  highlight?: Record<number, number>
  label?: (ply: number) => string | undefined
}

export function MoveList({ sans, highlight = {}, label }: Props) {
  if (sans.length === 0) return <div className="movelist muted">no moves yet</div>
  const rows = []
  for (let i = 0; i < sans.length; i += 2) {
    rows.push(
      <span key={i} className="moverow">
        <span className="moveno">{i / 2 + 1}.</span>
        {[i, i + 1]
          .filter((ply) => ply < sans.length)
          .map((ply) => {
            const a = highlight[ply] ?? 0
            return (
              <span
                key={ply}
                className={ply === sans.length - 1 ? 'mv last' : 'mv'}
                style={a > 0 ? { background: `rgba(46, 134, 171, ${a})`, color: a > 0.5 ? '#fff' : undefined } : undefined}
                title={label?.(ply)}
              >
                {sans[ply]}
              </span>
            )
          })}
      </span>,
    )
  }
  return <div className="movelist">{rows}</div>
}
