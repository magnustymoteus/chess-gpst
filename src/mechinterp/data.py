import chess.pgn


def games_from_pgn(path):
    """Yield each game as a list of UCI moves, e.g. ['e2e4', 'e7e5', 'g1f3', ...]."""
    with open(path) as f:
        while (game := chess.pgn.read_game(f)) is not None:
            yield [move.uci() for move in game.mainline_moves()]
