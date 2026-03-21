import csv
import os

DATASET_PATH = "data\\lichess_2k_positions.csv"
ROWS_TO_SHOW = 5


def preview_dataset(dataset_path: str, rows_to_show: int) -> None:
    if not os.path.exists(dataset_path):
        raise SystemExit(f"Dataset not found: {dataset_path}")

    if rows_to_show <= 0:
        raise SystemExit("--rows must be a positive integer.")

    with open(dataset_path, "r", newline="", encoding="utf-8") as dataset_file:
        reader = csv.DictReader(dataset_file)
        print(f"Previewing first {rows_to_show} rows from {dataset_path}\n")

        shown = 0
        for row in reader:
            shown += 1
            print(f"Row {shown}")
            print(f"  game_id:   {row['game_id']}")
            print(f"  ply:       {row['ply']}")
            print(f"  fen:       {row['fen']}")
            print(f"  uci_move:  {row['uci_move']}")
            print(f"  white_elo: {row['white_elo']}")
            print(f"  black_elo: {row['black_elo']}")
            print()

            if shown >= rows_to_show:
                break

    if shown == 0:
        print("Dataset exists but contains no rows.")


def main() -> None:
    preview_dataset(DATASET_PATH, ROWS_TO_SHOW)


if __name__ == "__main__":
    main()
