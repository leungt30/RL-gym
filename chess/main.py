import chess
import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------
# 1. Move encoding
# ----------------------------
# Simple starter approach:
# encode a move as from_square * 64 + to_square
# This gives 4096 possible move classes.
# It ignores promotion details for now, which is okay for a first prototype.
# Later you can extend this for promotions/castling-specific handling.

NUM_MOVE_CLASSES = 64 * 64


def move_to_index(move: chess.Move) -> int:
    return move.from_square * 64 + move.to_square


def index_to_move(index: int) -> chess.Move:
    from_sq = index // 64
    to_sq = index % 64
    return chess.Move(from_sq, to_sq)


# ----------------------------
# 2. Board -> tensor encoding
# ----------------------------
# 12 planes:
# White: P N B R Q K
# Black: p n b r q k
#
# Shape: (12, 8, 8)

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


def board_to_tensor(board: chess.Board) -> torch.Tensor:
    x = torch.zeros((12, 8, 8), dtype=torch.float32)

    for square, piece in board.piece_map().items():
        plane = PIECE_TO_PLANE[(piece.piece_type, piece.color)]
        row = 7 - chess.square_rank(square)
        col = chess.square_file(square)
        x[plane, row, col] = 1.0

    return x


# ----------------------------
# 3. Simple policy network
# ----------------------------
class ChessPolicyNet(nn.Module):
    def __init__(self, num_move_classes: int = NUM_MOVE_CLASSES):
        super().__init__()
        self.conv1 = nn.Conv2d(12, 64, kernel_size=3, padding=1)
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
        logits = self.fc2(x)
        return logits


# ----------------------------
# 4. Mask illegal moves
# ----------------------------
def legal_move_mask(board: chess.Board) -> torch.Tensor:
    mask = torch.zeros(NUM_MOVE_CLASSES, dtype=torch.bool)
    for move in board.legal_moves:
        idx = move_to_index(move)
        mask[idx] = True
    return mask


def pick_best_legal_move(board: chess.Board, logits: torch.Tensor) -> chess.Move:
    """
    logits: shape (4096,)
    """
    mask = legal_move_mask(board)

    masked_logits = logits.clone()
    masked_logits[~mask] = -1e9

    best_idx = torch.argmax(masked_logits).item()
    move = index_to_move(best_idx)

    if move not in board.legal_moves:
        raise ValueError("Decoded move was not legal. Promotion handling may be needed.")

    return move


# ----------------------------
# 5. Demo
# ----------------------------
def main():
    board = chess.Board()
    print(board)
    print("\nLegal moves:")
    print([str(m) for m in list(board.legal_moves)[:10]])

    x = board_to_tensor(board).unsqueeze(0)  # shape (1, 12, 8, 8)

    model = ChessPolicyNet()
    logits = model(x).squeeze(0)  # shape (4096,)

    move = pick_best_legal_move(board, logits)
    print("\nPredicted legal move:", move)

    board.push(move)
    print("\nBoard after move:")
    print(board)


if __name__ == "__main__":
    main()