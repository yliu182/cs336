# uv run pytest cs336-assignment1-basics/tests/test_train_bpe.py

from collections import defaultdict
import regex as re
import sys, torch, os
from multiprocessing import Pool
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


def find_chunk_boundaries(
    input_path: str,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(
        split_special_token, bytes
    ), "Must represent special token as a bytestring"

    # Open file in BINARY mode since we're working with bytes
    with open(input_path, "rb") as file:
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


def pre_tokenize_chunk(
    start_pos: int,
    end_pos: int,
    input_path: str,
    special_tokens: list[str] | None = None
) -> dict[str, int]:
    # Read the file in chunks
    ret = defaultdict(int)
    with open(input_path, "rb") as file:
        file.seek(start_pos)
        chunk_bytes = file.read(end_pos - start_pos)
        input_str = chunk_bytes.decode("utf-8")
        if not special_tokens:
            for match in re.finditer(PAT, input_str):
                pretoken = match.group()
                ret[pretoken] += 1
        else:
            # If we have special tokens, we need to split the input on them first
            # to avoid tokenizing parts of special tokens
            #
            # Build a regex pattern that matches any special token
            # Escape special regex characters in the tokens
            #
            # Let's say these are your special tokens
            # special_tokens = ["<|endoftext|>", "[MASK]", "user.name"]
            #
            # # WITHOUT escaping - these tokens contain special regex characters:
            # # "|" means OR in regex
            # # "[" and "]" define a character class
            # # "." matches any single character
            #
            # # WITH escaping:
            # escaped_tokens = [re.escape(tok) for tok in special_tokens]
            #
            # print("Original tokens:", special_tokens)
            # print("Escaped tokens:", escaped_tokens)
            # Original tokens: ['<|endoftext|>', '[MASK]', 'user.name']
            # Escaped tokens:  ['<\\|endoftext\\|>', '\\[MASK\\]', 'user\\.name']
            escaped_tokens = [re.escape(st) for st in special_tokens]
            special_pattern = '|'.join(escaped_tokens)
            parts = re.split(f"({special_pattern})", input_str)
            for part in parts:
                if part in special_tokens:
                    continue
                for match in re.finditer(PAT, part):
                    pretoken = match.group()
                    ret[pretoken] += 1
    return ret


def _get_new_pretoken_tuple(
    old_pretoken_tuple: tuple[bytes, ...],
    old_pair: tuple[bytes, bytes],
    merged_token: bytes
)-> tuple[bytes, ...]:
    ret: list[bytes] = []
    i = 0
    while i < len(old_pretoken_tuple):
        if i + 1 < len(old_pretoken_tuple) and old_pretoken_tuple[i] == old_pair[0] and old_pretoken_tuple[i+1] == old_pair[1]:
            ret.append(merged_token)
            i += 2
        else:
            ret.append(old_pretoken_tuple[i])
            i += 1
    return tuple(ret)

def _get_all_pairs(
    pretoken_tuple: tuple[bytes, ...],
)-> list[tuple[bytes, bytes]]:
    ret = []
    for i in range(len(pretoken_tuple) - 1):
        ret.append((pretoken_tuple[i], pretoken_tuple[i+1]))
    return ret


def train_bpe(
    input_path: str | os.PathLike,
    vocab_size: int,
    special_tokens: list[str],
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    num_processes = 4
    arg_list = []
    special_tokens = ["<|endoftext|>"]
    chunk_boundaries = find_chunk_boundaries(
        input_path,
        4,
        b"<|endoftext|>"
    )

    for i in range(len(chunk_boundaries) - 1):
        arg_list.append((chunk_boundaries[i], chunk_boundaries[i+1], input_path, special_tokens))

    with Pool(num_processes) as p:
        results = p.starmap(pre_tokenize_chunk, arg_list)

    merged_pretoken_cnt = defaultdict(int)
    for r_map in results:
        for k, v in r_map.items():
            merged_pretoken_cnt[k.encode('utf8')] += v

    # pretoken_tuple_freq:      dict[tuple[bytes, ...], int]                    # pretoken 切分 → 次数
    # pair_freq:          dict[tuple[bytes, bytes], int]                  # pair → 总次数
    # pair_to_pretokens:  dict[tuple[bytes, bytes], set[tuple[bytes, ...]]]  # pair → 含它的 pretoken 集合
    pair_freq = defaultdict(int)
    # pair_to_pretokens = {}
    pretoken_tuple_freq = {}

    for pretoken_bytes, freq in merged_pretoken_cnt.items():
        pretoken_tuple = tuple(bytes([b]) for b in pretoken_bytes)
        pretoken_tuple_freq[pretoken_tuple] = freq
        for i in range(len(list(pretoken_bytes)) -1):
            pair = (bytes([pretoken_bytes[i]]), bytes([pretoken_bytes[i+1]]))
            pair_freq[pair] += freq
    # pair_freq = {(b' ', b'd'): 31200}

    final_vocab = {}
    final_merges = []
    for i in range(0, 256, 1):
        final_vocab[i] = bytes([i])
    for i, special_token in enumerate(special_tokens):
        final_vocab[256 + i] = special_token.encode("utf-8")

    assert vocab_size > len(
        final_vocab
    ), "Target vocab size must be larger than the number of special tokens"

    num_to_merge = vocab_size - len(final_vocab)
    for _ in range(num_to_merge):
        if not pair_freq:
            break
        old_pair = max(pair_freq, key = lambda k: (pair_freq[k], k))
        merged_token = b"".join([old_pair[0], old_pair[1]])
        final_merges.append(old_pair)
        new_id = len(final_vocab)
        final_vocab[new_id] = merged_token
        # 假设这轮合并 (b't', b'h') → b'th'，处理 pretoken " the"，它出现 cnt = 100 次：
        # old_pretoken_tuple = (b' ', b't', b'h', b'e')
        # new_pretoken_tuple = (b' ', b'th', b'e')
        affected_pretoken_tuples = [
            pretoken_tuple
            for pretoken_tuple in pretoken_tuple_freq
            if old_pair in _get_all_pairs(pretoken_tuple)
        ]
        for old_pretoken_tuple in affected_pretoken_tuples:
            new_pretoken_tuple = _get_new_pretoken_tuple(old_pretoken_tuple, old_pair, merged_token)
            # pretoken_tuple_freq:      dict[tuple[bytes, ...], int]                    # pretoken 切分 → 次数
            # pair_freq:          dict[tuple[bytes, bytes], int]                  # pair → 总次数
            tuple_freq = pretoken_tuple_freq.pop(old_pretoken_tuple)
            pretoken_tuple_freq[new_pretoken_tuple] = pretoken_tuple_freq.get(new_pretoken_tuple, 0) + tuple_freq

            for p in _get_all_pairs(old_pretoken_tuple):
                pair_freq[p] -= tuple_freq
            for p in _get_all_pairs(new_pretoken_tuple):
                pair_freq[p] = pair_freq.get(p, 0) + tuple_freq
        pair_freq.pop(old_pair)

    return tuple([final_vocab, final_merges])
