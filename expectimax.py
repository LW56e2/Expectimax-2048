import numpy as np
import c2048


class RemoteEvaluator:
    """The 'API Client' that talks to the central GPU Server"""
    __slots__ = ['worker_id', 'req_queue', 'res_pipe']

    def __init__(self, worker_id, req_queue, res_pipe):
        self.worker_id = worker_id
        self.req_queue = req_queue
        self.res_pipe = res_pipe

    def get_policy(self, boards_arr):
        self.req_queue.put((self.worker_id, 'policy', boards_arr))
        return self.res_pipe.recv()

    def get_value(self, boards_arr):
        self.req_queue.put((self.worker_id, 'value', boards_arr))
        return self.res_pipe.recv()


class StateNode:
    __slots__ = ['board', 'value', 'children']

    def __init__(self, board):
        self.board = board
        self.value = 0.0
        self.children = []



def get_best_move(game, evaluator, depth=5, top_k_moves=2):
    root_board_int = game.get_board()

    empty_cells = sum(((root_board_int >> (i * 4)) & 0xF) == 0 for i in range(16))
    if empty_cells > 7:
        search_depth = depth - 1
    elif empty_cells <= 4:
        search_depth = depth + 1
    else:
        search_depth = depth

    player_layers = [{} for _ in range(search_depth + 1)]
    chance_layers = [{} for _ in range(search_depth)]

    root = StateNode(root_board_int)
    player_layers[0][root_board_int] = root

    for d in range(search_depth):
        curr_boards = list(player_layers[d].keys())
        if not curr_boards: break

        # 1. SEND BATCH TO GPU SERVER
        boards_arr = np.array(curr_boards, dtype=np.uint64)
        logits = evaluator.get_policy(boards_arr)

        # Numpy equivalent of torch.argsort(descending=True)
        top_actions = np.argsort(logits, axis=1)[:, ::-1][:, :top_k_moves]

        for i, board_int in enumerate(curr_boards):
            node = player_layers[d][board_int]
            actions = top_actions[i]

            for action in actions:
                if action == 0:
                    new_board = c2048.move_up(board_int)
                elif action == 1:
                    new_board = c2048.move_down(board_int)
                elif action == 2:
                    new_board = c2048.move_left(board_int)
                elif action == 3:
                    new_board = c2048.move_right(board_int)

                if new_board != board_int:
                    if new_board not in chance_layers[d]:
                        chance_layers[d][new_board] = StateNode(new_board)
                    node.children.append((action, chance_layers[d][new_board]))

        check_fours = (search_depth - d > 3)
        for board_int, chance_node in chance_layers[d].items():
            empty_slots = [slot for slot in range(16) if (board_int >> (slot * 4)) & 0xF == 0]
            if not empty_slots: continue

            cell_prob = 1.0 / len(empty_slots)
            for slot in empty_slots:
                board_2 = board_int | (1 << (slot * 4))
                if board_2 not in player_layers[d + 1]: player_layers[d + 1][board_2] = StateNode(board_2)
                prob_2 = 0.9 * cell_prob if check_fours else 1.0 * cell_prob
                chance_node.children.append((prob_2, player_layers[d + 1][board_2]))

                if check_fours:
                    board_4 = board_int | (2 << (slot * 4))
                    if board_4 not in player_layers[d + 1]: player_layers[d + 1][board_4] = StateNode(board_4)
                    prob_4 = 0.1 * cell_prob
                    chance_node.children.append((prob_4, player_layers[d + 1][board_4]))

    leaf_boards = list(player_layers[search_depth].keys())
    if leaf_boards:
        boards_arr = np.array(leaf_boards, dtype=np.uint64)
        # SEND LEAVES TO GPU SERVER
        values = evaluator.get_value(boards_arr)

        for i, board_int in enumerate(leaf_boards):
            player_layers[search_depth][board_int].value = values[i]

    for d in range(search_depth - 1, -1, -1):
        for chance_node in chance_layers[d].values():
            if not chance_node.children:
                chance_node.value = 0.0
            else:
                chance_node.value = sum(prob * child.value for prob, child in chance_node.children)

        for player_node in player_layers[d].values():
            if not player_node.children:
                player_node.value = -1000.0
            else:
                player_node.value = max(child.value for action, child in player_node.children)

    best_action, best_value = -1, float('-inf')
    for action, child in root.children:
        if child.value > best_value:
            best_value, best_action = child.value, action

    if best_action == -1:
        for backup_action in range(4):
            if backup_action == 0:
                nb = c2048.move_up(root_board_int)
            elif backup_action == 1:
                nb = c2048.move_down(root_board_int)
            elif backup_action == 2:
                nb = c2048.move_left(root_board_int)
            elif backup_action == 3:
                nb = c2048.move_right(root_board_int)
            if nb != root_board_int: return backup_action

    return best_action