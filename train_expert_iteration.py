import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import time
import sys
import torch.multiprocessing as mp
import queue
import numpy as np

import c2048
from game import Game2048
from model import StrategyNN, ValueNN
from expectimax import get_best_move, RemoteEvaluator


import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

# profiling imports
#import cProfile
#import pstats
#import io




def get_real_action(nn_action, rot_k, flip):
    """
    Translates the neural network's chosen action on a mathematically
    rotated/flipped board back to the correct move for the real game board.
    """
    GAME_ACTIONS = {
        'UP': 0,
        'DOWN': 1,
        'LEFT': 2,
        'RIGHT': 3
    }

    to_circular = {
        GAME_ACTIONS['UP']: 0,
        GAME_ACTIONS['RIGHT']: 1,
        GAME_ACTIONS['DOWN']: 2,
        GAME_ACTIONS['LEFT']: 3
    }
    from_circular = {v: k for k, v in to_circular.items()}

    circular_action = to_circular[nn_action]

    circular_action = (circular_action + rot_k) % 4

    if flip:
        if circular_action == 1:
            circular_action = 3
        elif circular_action == 3:
            circular_action = 1

    return from_circular[circular_action]




def train_networks(policy_nn, value_nn, dataset, device, epochs=5, batch_size=512, lr=1e-4):
    policy_nn.to(device)
    value_nn.to(device)
    policy_nn.train()
    value_nn.train()

    X = torch.stack([d[0] for d in dataset]).to(device)
    Y_policy = torch.tensor([d[1] for d in dataset], dtype=torch.long, device=device)
    Y_value = torch.tensor([d[2] for d in dataset], dtype=torch.float32, device=device).unsqueeze(1)

    loader = DataLoader(TensorDataset(X, Y_policy, Y_value), batch_size=batch_size, shuffle=True)
    optimizer_policy = optim.Adam(policy_nn.parameters(), lr=lr)
    optimizer_value = optim.Adam(value_nn.parameters(), lr=lr)

    for epoch in range(epochs):
        pol_loss_tot, val_loss_tot = 0.0, 0.0
        for batch_X, batch_Y_pol, batch_Y_val in loader:
            optimizer_policy.zero_grad()
            optimizer_value.zero_grad()

            pol_loss = nn.CrossEntropyLoss()(policy_nn(batch_X), batch_Y_pol)
            val_loss = nn.MSELoss()(value_nn(batch_X), batch_Y_val)

            pol_loss.backward()
            val_loss.backward()

            optimizer_policy.step()
            optimizer_value.step()

            pol_loss_tot += pol_loss.item()
            val_loss_tot += val_loss.item()

        print(
            f"    Epoch {epoch + 1}/{epochs} | Pol Loss: {pol_loss_tot / len(loader):.4f} | Val Loss: {val_loss_tot / len(loader):.1f}")

    policy_nn.cpu()
    value_nn.cpu()


# =========================================================================
# THE INFERENCE SERVER (Dedicated GPU Process)
# =========================================================================
def gpu_server(request_queue, result_pipes, policy_state, value_state):
    """Sits in a loop, gathering requests from all CPU workers into massive GPU batches."""
    device = torch.device("cuda")

    policy_nn = StrategyNN().to(device)
    policy_nn.load_state_dict(policy_state)
    policy_nn.eval()

    value_nn = ValueNN().to(device)
    value_nn.load_state_dict(value_state)
    value_nn.eval()

    #MAX_REQUESTS = 1024
    MAX_BOARDS_PER_MEGABATCH = 1000000
    GPU_CHUNK_SIZE = 16384

    while True:
        try:
            req = request_queue.get(timeout=0.05)
            if req == "STOP":
                break
        except queue.Empty:
            continue

        batch = [req]
        current_boards = len(req[2])

        while current_boards < MAX_BOARDS_PER_MEGABATCH:
            try:
                next_req = request_queue.get_nowait()
                batch.append(next_req)
                current_boards += len(next_req[2])
            except queue.Empty:
                break

        policy_reqs = [r for r in batch if r[1] == 'policy']
        value_reqs = [r for r in batch if r[1] == 'value']

        # --- PROCESS POLICIES ---
        if policy_reqs:
            all_boards = np.concatenate([r[2] for r in policy_reqs])
            tensors = c2048.batch_boards_to_tensor(all_boards)
            tensors_gpu = torch.from_numpy(tensors).to(device).flatten(1)

            # CHUNKED FORWARD PASS TO PREVENT OOM
            logits_list = []
            for i in range(0, len(tensors_gpu), GPU_CHUNK_SIZE):
                with torch.no_grad():
                    chunk_logits = policy_nn(tensors_gpu[i: i + GPU_CHUNK_SIZE]).cpu().numpy()
                logits_list.append(chunk_logits)

            logits = np.concatenate(logits_list, axis=0) if logits_list else np.array([])

            idx = 0
            for w_id, _, b_arr in policy_reqs:
                length = len(b_arr)
                result_pipes[w_id].send(logits[idx: idx + length])
                idx += length

        # --- PROCESS VALUES ---
        if value_reqs:
            all_boards = np.concatenate([r[2] for r in value_reqs])
            tensors = c2048.batch_boards_to_tensor(all_boards)
            tensors_gpu = torch.from_numpy(tensors).to(device).flatten(1)

            # CHUNKED FORWARD PASS TO PREVENT OOM
            values_list = []
            for i in range(0, len(tensors_gpu), GPU_CHUNK_SIZE):
                with torch.no_grad():
                    # Squeeze is safe here as long as we maintain dimensions
                    chunk_values = value_nn(tensors_gpu[i: i + GPU_CHUNK_SIZE]).squeeze(-1).cpu().numpy()
                values_list.append(chunk_values)

            values = np.concatenate(values_list, axis=0) if values_list else np.array([])

            idx = 0
            for w_id, _, b_arr in value_reqs:
                length = len(b_arr)
                result_pipes[w_id].send(values[idx: idx + length])
                idx += length


# THE WORKER (Pure CPU / Lightweight)
def play_single_game_worker(worker_id, depth, iteration, req_queue, res_pipe):
    """Completely lightweight. No PyTorch NN context exists in this process."""
    c2048.init_tables()
    game = Game2048()
    game_history = []

    # Initialize the API Client
    evaluator = RemoteEvaluator(worker_id, req_queue, res_pipe)

    while not game.is_game_over():
        board_int = game.get_board()

        # Pass the evaluator API instead of local neural nets
        best_action = get_best_move(game, evaluator, top_k_moves=3, depth=depth)
        moved, _ = game.move(best_action, add_random_tile=True)
        if not moved: break

        game_history.append((board_int, best_action))

    total_turns = len(game_history)
    augmented_data = []

    # Augment data locally on the CPU
    for i, (board_int, action) in enumerate(game_history):
        remaining_turns = total_turns - i
        numpy_arr = c2048.board_to_tensor(board_int)
        base_one_hot = torch.from_numpy(numpy_arr).reshape(16, 4, 4)

        for rot_k in range(4):
            for flip in [False, True]:
                aug_board = base_one_hot
                if flip: aug_board = torch.flip(aug_board, dims=[2])
                aug_board = torch.rot90(aug_board, k=rot_k, dims=[1, 2])
                # Ensure you still have get_real_action defined in this file!
                aug_action = get_real_action(action, rot_k, flip)
                augmented_data.append((aug_board.reshape(-1), aug_action, remaining_turns))

    temp_file = f"data/iter_{iteration}_worker_{worker_id}.pt"
    torch.save(augmented_data, temp_file)
    print(f"  [Worker {worker_id}] Finished. Survived {total_turns} turns.")
    return temp_file


# THE MAIN LOOP
def expert_iteration_loop(iterations=100, games_per_iter=128, depth=5, max_buffer=5000000):
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("data", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    policy_nn = StrategyNN().cpu()
    value_nn = ValueNN().cpu()
    if os.path.exists("checkpoints/policy_latest.pt"):
        policy_nn.load_state_dict(torch.load("checkpoints/policy_latest.pt", weights_only=True)['model_state_dict'])
    if os.path.exists("checkpoints/value_latest.pt"):
        value_nn.load_state_dict(torch.load("checkpoints/value_latest.pt", weights_only=True))

    torch.save({'model_state_dict': policy_nn.state_dict()}, "checkpoints/policy_latest.pt")
    torch.save(value_nn.state_dict(), "checkpoints/value_latest.pt")

    replay_buffer = []

    # We MUST use spawn for PyTorch CUDA safety
    ctx = mp.get_context('spawn')

    for iteration in range(1, iterations + 1):
        print(f"\n{'=' * 40}\nITERATION {iteration} (Depth {depth})\n{'=' * 40}")

        # 1. Setup Queues and Pipes for IPC
        request_queue = ctx.Queue()
        worker_pipes = {}
        server_pipes = {}

        for i in range(games_per_iter):
            recv_conn, send_conn = ctx.Pipe(duplex=False)
            worker_pipes[i] = recv_conn  # Worker reads from this
            server_pipes[i] = send_conn  # Server writes to this

        # 2. Launch the single central GPU Server
        gpu_process = ctx.Process(
            target=gpu_server,
            args=(request_queue, server_pipes, policy_nn.state_dict(), value_nn.state_dict())
        )
        gpu_process.start()

        print(f"Launching {games_per_iter} parallel workers...")
        start_time = time.time()

        # 3. Launch CPU workers manually (No ProcessPoolExecutor!)
        workers = []
        for i in range(games_per_iter):
            p = ctx.Process(
                target=play_single_game_worker,
                args=(i, depth, iteration, request_queue, worker_pipes[i])
            )
            p.start()
            workers.append(p)

        # 4. Wait for workers to finish and show progress
        finished_workers = 0
        for p in workers:
            p.join()
            finished_workers += 1
            progress = int((finished_workers / games_per_iter) * 30)
            sys.stdout.write(
                f"\r  Progress: [{'#' * progress}{'.' * (30 - progress)}] {finished_workers}/{games_per_iter} workers finished")
            sys.stdout.flush()

        print("\nAll workers completed their games.")
        print(f"  {games_per_iter} workers took {time.time() - start_time:.2f} seconds.")

        # 5. Gracefully kill the GPU Server
        request_queue.put("STOP")
        gpu_process.join()

        # 6. Load data directly from deterministic file paths
        print("Loading generated data...")
        for i in range(games_per_iter):
            file_path = f"data/iter_{iteration}_worker_{i}.pt"
            if os.path.exists(file_path):
                worker_data = torch.load(file_path, weights_only=False)
                replay_buffer.extend(worker_data)
                os.remove(file_path)

        if len(replay_buffer) > max_buffer:
            print(f"Buffer exceeded {max_buffer}. Trimming oldest data...")
            replay_buffer = replay_buffer[-max_buffer:]

        print(f"Training on {len(replay_buffer)} samples...")
        train_networks(policy_nn, value_nn, replay_buffer, device, epochs=3, batch_size=4096, lr=1e-5)

        torch.save({'model_state_dict': policy_nn.state_dict()}, f"checkpoints/policy_iter_{iteration}.pt")
        torch.save(value_nn.state_dict(), f"checkpoints/value_iter_{iteration}.pt")
        torch.save({'model_state_dict': policy_nn.state_dict()}, "checkpoints/policy_latest.pt")
        torch.save(value_nn.state_dict(), "checkpoints/value_latest.pt")

        print(f"Iteration {iteration} complete.")


if __name__ == "__main__":
    expert_iteration_loop(iterations=100, games_per_iter=96, depth=3, max_buffer=5000000)