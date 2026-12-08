#Ian Pawluczkowycz Section 32
#A Python program that evaluates an 8×8 chessboard and outputs a knight's valid piece-capturing moves in standard chess notation, sorted from highest to lowest material value.

PIECE_VALUES = {
    "P": 1,
    "B": 3,
    "R": 5,
    "Q": 9,
}

# All 8 possible L-shaped (row_offset, col_offset) moves for a knight
KNIGHT_OFFSETS = [
    (-2, -1), (-2, 1),
    (-1, -2), (-1, 2),
    (1, -2), (1, 2),
    (2, -1), (2, 1),
]


def to_chess_notation(row, col):
    """Convert 0-indexed (row, col) coordinates into standard knight move notation."""
    file_letter = chr(ord("a") + col)
    rank_number = 8 - row
    return f"N{file_letter}{rank_number}"


def selection_sort_moves(moves):
    """Sort a list of (value, move_notation) tuples in descending order by value."""
    n = len(moves)
    for i in range(n):
        max_idx = i
        for j in range(i + 1, n):
            if moves[j][0] > moves[max_idx][0]:
                max_idx = j
        moves[i], moves[max_idx] = moves[max_idx], moves[i]


def knight_ai(board, knight_position):
    """Find and print all material-gaining knight captures sorted best-first."""
    start_row, start_col = knight_position
    capturing_moves = []

    for row_offset, col_offset in KNIGHT_OFFSETS:
        new_row = start_row + row_offset
        new_col = start_col + col_offset

        # Check that the destination square is inside the 8x8 board
        if 0 <= new_row < 8 and 0 <= new_col < 8:
            target_square = board[new_row][new_col]
            if target_square in PIECE_VALUES:
                material_gain = PIECE_VALUES[target_square]
                move_str = to_chess_notation(new_row, new_col)
                capturing_moves.append((material_gain, move_str))

    # Sort capturing moves from highest material value to lowest
    selection_sort_moves(capturing_moves)

    # Print moves separated by spaces (prints a blank line if no captures exist)
    sorted_move_strings = [move_str for _, move_str in capturing_moves]
    print(" ".join(sorted_move_strings))


if __name__ == "__main__":
    # Read the 8x8 chessboard into a 2D list of characters
    chess_board = []
    for _ in range(8):
        row_chars = list(input().strip())
        chess_board.append(row_chars)

    # Read the knight's starting coordinates formatted as "row,col"
    row_str, col_str = input().strip().split(",")
    knight_pos = (int(row_str), int(col_str))

    knight_ai(chess_board, knight_pos)