"""Task 2: Unbeatable Tic-Tac-Toe using Minimax with Alpha-Beta pruning."""
WINS = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6),
        (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]
HUMAN, AI, EMPTY = "X", "O", " "


def winner(board):
    for a, b, c in WINS:
        if board[a] != EMPTY and board[a] == board[b] == board[c]:
            return board[a]
    return None


def moves(board):
    return [i for i, cell in enumerate(board) if cell == EMPTY]


def minimax(board, maximizing, alpha=-100, beta=100, depth=0):
    won = winner(board)
    if won == AI:
        return 10 - depth      # prefer faster wins
    if won == HUMAN:
        return depth - 10      # prefer slower losses
    if not moves(board):
        return 0
    best = -100 if maximizing else 100
    for m in moves(board):
        board[m] = AI if maximizing else HUMAN
        score = minimax(board, not maximizing, alpha, beta, depth + 1)
        board[m] = EMPTY
        if maximizing:
            best = max(best, score)
            alpha = max(alpha, best)
        else:
            best = min(best, score)
            beta = min(beta, best)
        if beta <= alpha:      # alpha-beta pruning
            break
    return best


def best_move(board):
    def score(m):
        board[m] = AI
        result = minimax(board, False)
        board[m] = EMPTY
        return result
    return max(moves(board), key=score)


def show(board):
    cells = [c if c != EMPTY else str(i + 1) for i, c in enumerate(board)]
    rows = [" | ".join(cells[i:i + 3]) for i in (0, 3, 6)]
    print("\n " + "\n---+---+---\n ".join(rows) + "\n")


def main():
    board = [EMPTY] * 9
    turn = HUMAN if input("Do you want to go first? (y/n): ").lower().startswith("y") else AI
    while not winner(board) and moves(board):
        if turn == HUMAN:
            show(board)
            choice = input("Your move (1-9): ").strip()
            if choice not in [str(m + 1) for m in moves(board)]:
                print("Invalid move, try again.")
                continue
            board[int(choice) - 1] = HUMAN
        else:
            m = best_move(board)
            board[m] = AI
            print(f"AI plays {m + 1}")
        turn = AI if turn == HUMAN else HUMAN
    show(board)
    print({AI: "AI wins!", HUMAN: "You win!", None: "It's a draw!"}[winner(board)])


if __name__ == "__main__":
    main()
