import regex as re
import time
import os
from typing import BinaryIO
from tqdm import tqdm
from collections import defaultdict
import multiprocessing as mp
# import concurrent.futures.ProcessPoolExecutor

def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))

def pretoken_sequential(file : BinaryIO, boundaries : list[int], boundary_indexes : list[int], special_tokens) -> dict[str, int]:
    "pretoken without parallization"
        
    pretokens_dict = dict()
    special_tokens_esc = [re.escape(special_token) for special_token in special_tokens]
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""" # The GPT2-style Pattern
    
    for i in boundary_indexes:
        start, end = boundaries[i], boundaries[i + 1]
        file.seek(start)
        chunk = file.read(end - start).decode("utf-8", errors="ignore")
        pattern = "|".join(special_tokens_esc)
        
        if len(special_tokens) != 0:
            chunks_split = re.split(pattern, chunk)
        else:
            chunks_split = [chunk]
            print("WARNING: the special tokens are empty.")
            
        for chunk in tqdm(chunks_split, desc = f"Pretokenize Chunk {i}", position = i):
            chunk_pretokens = re.finditer(PAT, chunk)
            
            for pretoken in chunk_pretokens:
                pretoken_string = pretoken.group()
                if pretoken_string in pretokens_dict:
                    pretokens_dict[pretoken_string] = pretokens_dict[pretoken_string] + 1
                else:
                    pretokens_dict[pretoken_string] = 1
    
    return pretokens_dict

def pretoken_worker(input_path : str, boundaries : list[int], boundary_indexes : list[int], special_tokens):
    # single-thread worker for pretoken_parallel
    # As a wrapper of pretoken_sequential
    with open(input_path, 'rb') as f:
        pretokens_dict = pretoken_sequential(f, boundaries, boundary_indexes, special_tokens)
    return pretokens_dict

def pretoken_parallel(input_path : str, boundaries : list[int], special_tokens, num_of_process) -> dict[str, int]:

    # Multiprocessing
    inputs = [(input_path, boundaries, [boundary_idx], special_tokens) for boundary_idx in list(range(len(boundaries) - 1))] # one worker, one chunk
    tqdm_lock = tqdm.get_lock()
    with mp.Pool(processes = num_of_process, initializer = tqdm.set_lock, initargs=(tqdm_lock, )) as pool:
        pretokens_dicts = pool.starmap(pretoken_worker, inputs)
    
    # union the results from multiprocessing
    res_dict = defaultdict(lambda : 0)
    for pretokens_dict in pretokens_dicts:
        for pretoken, counts in pretokens_dict.items():
            res_dict[pretoken] += counts
    
    return res_dict

def train_bpe(input_path : str, vocab_size: int, special_tokens :  list[str]) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    num_of_process = 8
    
    with open(input_path, 'rb') as f:
        start_time = time.perf_counter()
        boundaries = find_chunk_boundaries(f, num_of_process, b"<|endoftext|>")
        end_time = time.perf_counter()
        print(f"Time of boundary calculation: {end_time - start_time} second")
        print(f"Find the Boundaries {boundaries} in time")

        start_time = time.perf_counter()
        pretokens = pretoken_parallel(input_path, boundaries, special_tokens, num_of_process=num_of_process)
        end_time = time.perf_counter()
        tqdm.write(f"\n \n \npretokenization done in {end_time - start_time} seconds")
    return None

if __name__ == "__main__":
    special_tokens = ["<|endoftext|>"]
    vocab_size = 2000
    input_path = "/home/xiang/stanford-cs336/cs336-assignment1-basics/data/TinyStoriesV2-GPT4-train.txt"
    
    train_bpe(input_path, vocab_size, special_tokens)