// Small chess helpers. The server does all rule checking; the client only reads
// FEN placement and the list of legal UCI moves the server sends.

export type Piece = 'p' | 'n' | 'b' | 'r' | 'q' | 'k' | 'P' | 'N' | 'B' | 'R' | 'Q' | 'K'
export type Promo = 'q' | 'r' | 'b' | 'n'
export type Overlay = Record<string, { color: string; alpha: number }>
export type Arrow = { from: string; to: string; weight: number }

const FILES = 'abcdefgh'

/** 8 rows, row 0 = rank 8, col 0 = file a. Only the placement field is read. */
export function parseFen(fen: string): (Piece | null)[][] {
  const placement = fen.split(' ')[0]
  return placement.split('/').map((rank) => {
    const row: (Piece | null)[] = []
    for (const ch of rank) {
      if (ch >= '1' && ch <= '8') for (let i = 0; i < Number(ch); i++) row.push(null)
      else row.push(ch as Piece)
    }
    return row
  })
}

export function squareName(row: number, col: number): string {
  return FILES[col] + String(8 - row)
}

/** [row, col] of a square name such as "e4". */
export function squareCoords(square: string): [number, number] {
  return [8 - Number(square[1]), FILES.indexOf(square[0])]
}

export function targetsFrom(from: string, legal: string[]): string[] {
  const targets = new Set(legal.filter((m) => m.slice(0, 2) === from).map((m) => m.slice(2, 4)))
  return [...targets].sort()
}

export function isPromotion(from: string, to: string, legal: string[]): boolean {
  return legal.some((m) => m.length === 5 && m.slice(0, 4) === from + to)
}

export function moveFor(from: string, to: string, legal: string[], promo: Promo = 'q'): string | null {
  const uci = isPromotion(from, to, legal) ? from + to + promo : from + to
  return legal.includes(uci) ? uci : null
}
