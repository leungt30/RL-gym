import argparse
import csv
import io
import os
import sys
from typing import Optional

# Running this file directly from the repo makes the local `chess/` folder show
# up first on sys.path, which can shadow the installed `python-chess` package.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR in sys.path:
    sys.path.remove(SCRIPT_DIR)

import requests
import zstandard as zstd
import chess
import chess.pgn

DEFAULT_URL = "https://database.lichess.org/standard/lichess_db_standard_rated_2026-01.pgn.zst"
DEFAULT_OUTPUT = "data\\lichess_2k_positions.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Stream a Lichess .pgn.zst archive, filter games by Elo, and write one "
            "training row per board position."
        )
    )
    parser.add_argument("--url", default=DEFAULT_URL, help="Remote .pgn.zst URL to stream")
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help="CSV output path with columns: game_id, ply, fen, uci_move, white_elo, black_elo",
    )
    parser.add_argument(
        "--target-games",
        type=int,
        default=50_000,
        help="Stop after collecting this many qualifying games",
    )
    parser.add_argument(
        "--min-elo",
        type=int,
        default=2000,
        help="Minimum Elo required for each player",
    )
    parser.add_argument(
        "--status-every",
        type=int,
        default=500,
        help="Print progress every N accepted games",
    )
    return parser.parse_args()


def parse_elo(raw_value: Optional[str]) -> Optional[int]:
    if raw_value is None:
        return None

    raw_value = raw_value.strip()
    if not raw_value or raw_value == "?":
        return None

    try:
        return int(raw_value)
    except ValueError:
        return None


def game_meets_elo_threshold(game: chess.pgn.Game, min_elo: int) -> bool:
    white_elo = parse_elo(game.headers.get("WhiteElo"))
    black_elo = parse_elo(game.headers.get("BlackElo"))

    if white_elo is None or black_elo is None:
        return False

    return white_elo >= min_elo and black_elo >= min_elo


def write_game_positions(writer: csv.DictWriter, game: chess.pgn.Game, game_id: int) -> int:
    board = game.board()
    node = game
    rows_written = 0

    white_elo = parse_elo(game.headers.get("WhiteElo"))
    black_elo = parse_elo(game.headers.get("BlackElo"))

    ply = 1
    while node.variations:
        next_node = node.variation(0)
        move = next_node.move

        writer.writerow(
            {
                "game_id": game_id,
                "ply": ply,
                "fen": board.fen(),
                "uci_move": move.uci(),
                "white_elo": white_elo,
                "black_elo": black_elo,
            }
        )

        board.push(move)
        node = next_node
        rows_written += 1
        ply += 1

    return rows_written


def stream_games(url: str):
    response = requests.get(url, stream=True, timeout=60)
    response.raise_for_status()
    response.raw.decode_content = False

    dctx = zstd.ZstdDecompressor()
    byte_stream = dctx.stream_reader(response.raw)
    text_stream = io.TextIOWrapper(byte_stream, encoding="utf-8", errors="replace")
    return response, byte_stream, text_stream


def build_dataset(
    url: str,
    output_path: str,
    target_games: int,
    min_elo: int,
    status_every: int,
) -> None:
    response, byte_stream, text_stream = stream_games(url)
    accepted_games = 0
    scanned_games = 0
    rows_written = 0

    try:
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        with open(output_path, "w", newline="", encoding="utf-8") as output_file:
            writer = csv.DictWriter(
                output_file,
                fieldnames=["game_id", "ply", "fen", "uci_move", "white_elo", "black_elo"],
            )
            writer.writeheader()

            while accepted_games < target_games:
                game = chess.pgn.read_game(text_stream)
                if game is None:
                    break

                scanned_games += 1
                if not game_meets_elo_threshold(game, min_elo):
                    continue

                accepted_games += 1
                rows_written += write_game_positions(writer, game, accepted_games)

                if accepted_games % status_every == 0:
                    print(
                        f"Accepted {accepted_games}/{target_games} games "
                        f"after scanning {scanned_games} games. "
                        f"Wrote {rows_written} position rows so far."
                    )
    finally:
        text_stream.close()
        byte_stream.close()
        response.close()

    print(
        f"Finished with {accepted_games} accepted games, "
        f"{rows_written} position rows, output saved to {output_path}."
    )

    if accepted_games < target_games:
        print(
            "Archive ended before reaching the requested number of qualifying games. "
            "Try another month or lower the Elo threshold."
        )


def main() -> None:
    args = parse_args()
    build_dataset(
        url=args.url,
        output_path=args.output,
        target_games=args.target_games,
        min_elo=args.min_elo,
        status_every=args.status_every,
    )


if __name__ == "__main__":
    main()
