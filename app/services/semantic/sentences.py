from functools import cache
import re

from app.services.semantic.models import Sentence


@cache
def _sentencizer():
    import spacy

    nlp = spacy.blank("en")
    nlp.add_pipe("sentencizer")
    return nlp


def split_sentences(text: str) -> list[Sentence]:
    """Split markdown-ish text into sentences, keeping headings with the next sentence."""
    sentences: list[Sentence] = []
    headings: list[str] = []

    def add(sentence_text: str) -> None:
        sentences.append(Sentence(len(sentences), sentence_text))

    # Treat Markdown blocks separately so an unpunctuated heading or list
    # item cannot consume the first sentence of the next block.
    blocks = re.split(r"\n\s*\n|\n(?= *(?:#{1,6} |[-*+] |\d+\. ))", text)
    for block in blocks:
        block = block.strip()
        if not block:
            continue
        if re.match(r"^#{1,6} ", block):
            heading, _, block = block.partition("\n")
            headings.append(heading)
            block = block.strip()
        if not block:
            continue
        # Keep a numbered list marker outside the sentence tokenizer.
        marker = re.match(r"^(?:[-*+]|\d+\.) ", block)
        prefix = marker.group() if marker else ""
        body = block[len(prefix) :]
        for span in _sentencizer()(" ".join(body.split())).sents:
            sentence = span.text.strip()
            if sentence:
                add("\n".join([*headings, prefix + sentence]))
                headings.clear()
                prefix = ""
    if headings:
        add("\n".join(headings))
    return sentences


def build_context_windows(sentences: list[Sentence], window_size: int = 1) -> list[str]:
    """Build a short window around each sentence for similarity comparison."""
    if window_size < 0:
        raise ValueError("window_size must be nonnegative")
    windows: list[str] = []
    for index in range(len(sentences)):
        start = max(0, index - window_size)
        end = index + window_size + 1
        windows.append(" ".join(sentence.text for sentence in sentences[start:end]))
    return windows
