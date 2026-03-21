import csv
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR in sys.path:
    sys.path.remove(SCRIPT_DIR)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, random_split
import chess
from tqdm import tqdm

DATASET_PATH = "data\\lichess_2k_positions.csv"
MODEL_SAVE_PATH = "models\\chess_policy.pt"
BEST_MODEL_SAVE_PATH = "models\\chess_policy_best.pt"
CHECKPOINT_TEMPLATE = "models\\chess_policy_epoch_{epoch}.pt"
RESUME_CHECKPOINT_PATH = None

BATCH_SIZE = 64
NUM_WORKERS = 0
SHUFFLE_TRAIN = True
PIN_MEMORY = True

NUM_MOVE_CLASSES = 64 * 64 * 5
NUM_INPUT_PLANES = 18
EPOCHS = 10
LEARNING_RATE = 1e-3
VALIDATION_SPLIT = 0.1
RANDOM_SEED = 42

PIECE_TO_PLANE = {
    (chess.PAWN, chess.WHITE): 0,
    (chess.KNIGHT, chess.WHITE): 1,
    (chess.BISHOP, chess.WHITE): 2,
    (chess.ROOK, chess.WHITE): 3,
    (chess.QUEEN, chess.WHITE): 4,
    (chess.KING, chess.WHITE): 5,
    (chess.PAWN, chess.BLACK): 6,
    (chess.KNIGHT, chess.BLACK): 7,
    (chess.BISHOP, chess.BLACK): 8,
    (chess.ROOK, chess.BLACK): 9,
    (chess.QUEEN, chess.BLACK): 10,
    (chess.KING, chess.BLACK): 11,
}

PROMOTION_TO_OFFSET = {
    None: 0,
    chess.QUEEN: 1,
    chess.ROOK: 2,
    chess.BISHOP: 3,
    chess.KNIGHT: 4,
}


def square_to_row_col(square: chess.Square) -> tuple[int, int]:
    row = 7 - chess.square_rank(square)
    col = chess.square_file(square)
    return row, col


def move_to_index(move: chess.Move) -> int:
    promotion_offset = PROMOTION_TO_OFFSET.get(move.promotion)
    if promotion_offset is None:
        raise ValueError(f"Unsupported promotion piece in move: {move.uci()}")

    return promotion_offset * 4096 + move.from_square * 64 + move.to_square


def board_to_tensor(board: chess.Board) -> torch.Tensor:
    x = torch.zeros((NUM_INPUT_PLANES, 8, 8), dtype=torch.float32)

    for square, piece in board.piece_map().items():
        plane = PIECE_TO_PLANE[(piece.piece_type, piece.color)]
        row, col = square_to_row_col(square)
        x[plane, row, col] = 1.0

    x[12].fill_(1.0 if board.turn == chess.WHITE else 0.0)

    if board.has_kingside_castling_rights(chess.WHITE):
        x[13].fill_(1.0)
    if board.has_queenside_castling_rights(chess.WHITE):
        x[14].fill_(1.0)
    if board.has_kingside_castling_rights(chess.BLACK):
        x[15].fill_(1.0)
    if board.has_queenside_castling_rights(chess.BLACK):
        x[16].fill_(1.0)

    if board.ep_square is not None:
        row, col = square_to_row_col(board.ep_square)
        x[17, row, col] = 1.0

    return x


class ChessMoveDataset(Dataset):
    def __init__(self, dataset_path: str):
        if not os.path.exists(dataset_path):
            raise FileNotFoundError(f"Dataset not found: {dataset_path}")

        self.samples = []
        with open(dataset_path, "r", newline="", encoding="utf-8") as dataset_file:
            reader = csv.DictReader(dataset_file)
            for row in reader:
                self.samples.append((row["fen"], row["uci_move"]))

        if not self.samples:
            raise ValueError(f"Dataset is empty: {dataset_path}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        fen, uci_move = self.samples[index]
        board = chess.Board(fen)
        move = chess.Move.from_uci(uci_move)

        x = board_to_tensor(board)
        y = torch.tensor(move_to_index(move), dtype=torch.long)
        return x, y, fen


class ChessPolicyNet(nn.Module):
    def __init__(self, num_input_planes: int = NUM_INPUT_PLANES, num_move_classes: int = NUM_MOVE_CLASSES):
        super().__init__()
        self.conv1 = nn.Conv2d(num_input_planes, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(128 * 8 * 8, 512)
        self.fc2 = nn.Linear(512, num_move_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def legal_move_mask(board: chess.Board) -> torch.Tensor:
    mask = torch.zeros(NUM_MOVE_CLASSES, dtype=torch.bool)
    for move in board.legal_moves:
        mask[move_to_index(move)] = True
    return mask


def mask_and_softmax_batch(logits: torch.Tensor, fens: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    legal_masks = []
    for fen in fens:
        legal_masks.append(legal_move_mask(chess.Board(fen)))

    legal_masks = torch.stack(legal_masks, dim=0).to(logits.device)
    masked_logits = logits.masked_fill(~legal_masks, float("-inf"))
    probabilities = torch.softmax(masked_logits, dim=1)
    return masked_logits, probabilities


def create_dataloaders(dataset_path: str) -> tuple[DataLoader, DataLoader]:
    dataset = ChessMoveDataset(dataset_path)

    validation_size = int(len(dataset) * VALIDATION_SPLIT)
    validation_size = max(1, validation_size)
    train_size = len(dataset) - validation_size
    if train_size <= 0:
        raise ValueError("Validation split leaves no samples for training.")

    generator = torch.Generator().manual_seed(RANDOM_SEED)
    train_dataset, validation_dataset = random_split(
        dataset,
        [train_size, validation_size],
        generator=generator,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=SHUFFLE_TRAIN,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
    )
    return train_loader, validation_loader


def run_validation(model: nn.Module, dataloader: DataLoader, device: torch.device) -> float:
    model.eval()
    total_loss = 0.0
    total_samples = 0

    validation_progress = tqdm(dataloader, total=len(dataloader), desc="Validation", leave=False)
    with torch.no_grad():
        for inputs, targets, fens in validation_progress:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            logits = model(inputs)
            masked_logits, _ = mask_and_softmax_batch(logits, list(fens))
            loss = F.cross_entropy(masked_logits, targets)

            batch_size = inputs.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size
            validation_progress.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / total_samples


def save_checkpoint(
    checkpoint_path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    train_loss: float,
    validation_loss: float,
) -> None:
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": train_loss,
            "validation_loss": validation_loss,
        },
        checkpoint_path,
    )


def load_checkpoint(
    checkpoint_path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[int, float]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    start_epoch = checkpoint["epoch"] + 1
    best_validation_loss = checkpoint.get("validation_loss", float("inf"))
    return start_epoch, best_validation_loss


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("PyTorch version:", torch.__version__)
    print(f"Using device: {device}")

    train_loader, validation_loader = create_dataloaders(DATASET_PATH)
    print(f"Loaded dataset from {DATASET_PATH}")
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(validation_loader.dataset)}")

    model = ChessPolicyNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    model_dir = os.path.dirname(MODEL_SAVE_PATH)
    if model_dir:
        os.makedirs(model_dir, exist_ok=True)

    start_epoch = 1
    best_validation_loss = float("inf")
    if RESUME_CHECKPOINT_PATH is not None:
        start_epoch, best_validation_loss = load_checkpoint(
            RESUME_CHECKPOINT_PATH,
            model,
            optimizer,
            device,
        )
        print(f"Resumed from {RESUME_CHECKPOINT_PATH} at epoch {start_epoch - 1}")

    for epoch in range(start_epoch, EPOCHS + 1):
        model.train()
        total_train_loss = 0.0
        total_train_samples = 0

        train_progress = tqdm(
            train_loader,
            total=len(train_loader),
            desc=f"Train {epoch}/{EPOCHS}",
        )

        for inputs, targets, fens in train_progress:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad()

            logits = model(inputs)
            masked_logits, probabilities = mask_and_softmax_batch(logits, list(fens))

            loss = F.cross_entropy(masked_logits, targets)
            loss.backward()
            optimizer.step()

            batch_size = inputs.size(0)
            total_train_loss += loss.item() * batch_size
            total_train_samples += batch_size

            train_progress.set_postfix(
                loss=f"{loss.item():.4f}",
                target_prob=f"{probabilities[0, targets[0]].item():.6f}",
            )

        average_train_loss = total_train_loss / total_train_samples
        validation_loss = run_validation(model, validation_loader, device)

        print(
            f"Epoch {epoch}/{EPOCHS} "
            f"train_loss={average_train_loss:.4f} "
            f"val_loss={validation_loss:.4f}"
        )

        checkpoint_path = CHECKPOINT_TEMPLATE.format(epoch=epoch)
        save_checkpoint(
            checkpoint_path,
            model,
            optimizer,
            epoch,
            average_train_loss,
            validation_loss,
        )
        print(f"Saved epoch {epoch} checkpoint to {checkpoint_path}")

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            save_checkpoint(
                BEST_MODEL_SAVE_PATH,
                model,
                optimizer,
                epoch,
                average_train_loss,
                validation_loss,
            )
            print(f"Saved best checkpoint to {BEST_MODEL_SAVE_PATH}")

    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print(f"Saved final model weights to {MODEL_SAVE_PATH}")


if __name__ == "__main__":
    main()
