FILES = "abcdefgh"


def sq(f, r):
    return FILES[f] + str(r + 1)  # (0,0) -> 'a1'


def all_uci_moves():
    moves = []
    for f in range(8):
        for r in range(8):
            for df in range(-7, 8):
                for dr in range(-7, 8):
                    if (df, dr) == (0, 0):
                        continue
                    queen_like = df == 0 or dr == 0 or abs(df) == abs(dr)
                    knight_like = {abs(df), abs(dr)} == {1, 2}
                    f2, r2 = f + df, r + dr
                    if (queen_like or knight_like) and 0 <= f2 < 8 and 0 <= r2 < 8:
                        moves.append(sq(f, r) + sq(f2, r2))
    for f in range(8):  # promotions
        for df in (-1, 0, 1):
            if 0 <= f + df < 8:
                for p in "qrbn":
                    moves.append(sq(f, 6) + sq(f + df, 7) + p)  # white
                    moves.append(sq(f, 1) + sq(f + df, 0) + p)  # black
    return moves


SPECIALS = ["<pad>", "<bos>"]
VOCAB = SPECIALS + all_uci_moves()  # 2 + 1968 = 1970 tokens
stoi = {m: i for i, m in enumerate(VOCAB)}  # string -> id
itos = VOCAB  # id -> string


def encode(moves):
    return [stoi["<bos>"]] + [stoi[m] for m in moves]


def decode(ids):
    return [itos[i] for i in ids]
