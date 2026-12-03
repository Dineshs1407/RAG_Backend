from collections import deque
from collections.abc import Callable

import tiktoken

DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def make_token_counter(encoding: str = "cl100k_base") -> Callable[[str], int]:
    """Return a function that counts tiktoken tokens in a string.

    The encoder is built once here, since creating it is expensive.
    """
    encoder = tiktoken.get_encoding(encoding)
    return lambda s: len(encoder.encode(s, disallowed_special=()))


def bisect_to_fit(
    text: str, chunk_size: int, token_count: Callable[[str], int]
) -> list[tuple[str, int]]:
    """Halve text until each part fits chunk_size tokens; return (part, tokens) pairs.

    A single character is returned as is, even if it is too long.
    """
    tokens = token_count(text)
    if tokens <= chunk_size or len(text) == 1:
        return [(text, tokens)]

    mid = len(text) // 2
    return bisect_to_fit(text[:mid], chunk_size, token_count) + bisect_to_fit(
        text[mid:], chunk_size, token_count
    )


def split_recursive(
    text: str,
    separators: list[str],
    chunk_size: int,
    token_count: Callable[[str], int],
) -> list[tuple[str, int]]:
    """Split text on the first separator it contains, recursing on pieces that are too long.

    Separators stay attached to their pieces. With no separators left, the text
    is cut into fixed slices. Returns (piece, tokens) pairs so tokens are never recomputed.
    """
    tokens = token_count(text)
    if tokens <= chunk_size:
        return [(text, tokens)]

    # A missing separator would hand the same text to the next level and measure it again.
    while separators and separators[0] and separators[0] not in text:
        separators = separators[1:]

    if not separators or separators[0] == "":
        # Character-stride heuristic; bisect_to_fit enforces the token budget.
        stride = max(1, chunk_size)
        slices = (text[i : i + stride] for i in range(0, len(text), stride))
        return [pair for s in slices for pair in bisect_to_fit(s, chunk_size, token_count)]

    sep, rest = separators[0], separators[1:]
    parts = text.split(sep)
    pieces = [part + sep for part in parts[:-1]]
    pieces.append(parts[-1])

    result: list[tuple[str, int]] = []
    for piece in pieces:
        if not piece:
            continue
        result.extend(split_recursive(piece, rest, chunk_size, token_count))
    return result


def merge_pieces(
    pieces: list[tuple[str, int]], chunk_size: int, chunk_overlap: int
) -> list[str]:
    """Join pieces into chunks of at most chunk_size tokens.

    Each new chunk starts with the previous chunk's trailing pieces, up to chunk_overlap.
    """
    window: deque[tuple[str, int]] = deque()
    total = 0
    chunks: list[str] = []

    for piece, tokens in pieces:
        if total + tokens > chunk_size and window:
            chunks.append("".join(p for p, _ in window))
            while window and (total > chunk_overlap or total + tokens > chunk_size):
                total -= window.popleft()[1]
        window.append((piece, tokens))
        total += tokens

    if window:
        chunks.append("".join(p for p, _ in window))
    return chunks


def recursive_chunk(
    text: str,
    chunk_size: int = 512,
    chunk_overlap: int = 50,
    separators: list[str] | None = None,
    encoding: str = "cl100k_base",
) -> list[str]:
    """Split text into overlapping chunks of at most chunk_size tokens.

    Raises ValueError if chunk_size <= 0 or chunk_overlap is not in [0, chunk_size).
    """
    if not text:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")

    if separators is None:
        separators = DEFAULT_SEPARATORS
    token_count = make_token_counter(encoding)
    pieces = split_recursive(text, separators, chunk_size, token_count)
    return merge_pieces(pieces, chunk_size, chunk_overlap)
