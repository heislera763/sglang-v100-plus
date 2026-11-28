r"""Encode a long rendered chat prompt in parallel with ids identical to
``tokenizer.encode(text, **encode_kwargs)``.

A HF fast tokenizer first splits the text at added tokens and runs the
normalizer, pre-tokenizer and model on each piece in between independently.
Cutting the text right after an added-token match therefore cannot change the
ids, so the pieces go through the backend's ``encode_batch``, which runs on the
tokenizers (rayon) thread pool.

A single message is often most of the prompt, so long gaps between added
tokens are also cut at pre-token boundaries, but only for the exact
Split-regex + ByteLevel + BPE pipeline of GLM / Llama-3 style tokenizers
(``_INTRA_SPLIT_REGEX``). For that regex, a match containing a letter ends at
the last letter of a run (only the ``'s``-style and ``?\p{L}+`` alternatives
contain letters) and a match containing ``\n`` never continues into a letter,
so "letter|space letter" and "\n|letter" are always pre-token boundaries.
Truncating a chunk after a letter cannot change any match; after ``\n`` the
only lookahead that could flip (``\s+(?!\S)``) is shadowed by the earlier
``\s*[\r\n]+`` alternative. BPE never merges across pre-tokens.

Any configuration where that argument does not hold falls back to the original
encode: slow or wrapped tokenizers, specials added by the post-processor,
post-processors that can rewrite sequence ids, lstrip / rstrip / single_word
added tokens, pre-tokenizers that treat the first piece of a sequence
differently (Metaspace), split_special_tokens, and truncation or padding left
enabled on the backend.

``encode_prompt_segments`` serves renderers that hand over the prompt as
segments with their special tokens on their own. Those are the cut points, so
the prompt is not scanned and no length threshold applies, and the ids of the
text between them are cached per tokenizer: text that recurs across requests,
like the system prompt, the tool list and earlier turns, is encoded once.

Gated by SGLANG_PARALLEL_PROMPT_ENCODE and SGLANG_PARALLEL_PROMPT_ENCODE_MIN_CHARS.
"""

import json
import logging
import os
import re
import threading
import time
import weakref
from collections import OrderedDict
from itertools import chain

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# Adjacent pieces are merged up to this size; tiny inputs only add per-input
# overhead in encode_batch.
_MIN_CHUNK_CHARS = 2048
_MAX_CHUNKS = 64

# Per tokenizer; a text longer than the entry limit is encoded but not kept.
_SEGMENT_CACHE_MAX_TOKENS = 1 << 20
_SEGMENT_CACHE_MAX_ENTRY_TOKENS = _SEGMENT_CACHE_MAX_TOKENS // 8

# Multi-turn prefix cache for `parallel_prompt_encode`: keeps recent rendered
# prompts and their safe added-token cut offsets so repeated agent/tool turns
# only re-encode the newly appended suffix.
_PREFIX_CACHE_MIN_CHARS = 4096
_PREFIX_CACHE_MAX_ENTRIES = 8
_PREFIX_CACHE_MAX_TOKENS = 2 << 20
_PREFIX_CACHE_MAX_CUTS = 1024

# Pre-tokenizers that act on each piece independently of its position in the
# sequence. Metaspace (prepend_scheme="first") and anything unknown are not.
_SAFE_PRE_TOKENIZERS = {
    "ByteLevel",
    "Split",
    "Digits",
    "Punctuation",
    "Whitespace",
    "WhitespaceSplit",
    "BertPreTokenizer",
    "CharDelimiterSplit",
    "UnicodeScripts",
}

_ID_PRESERVING_POST_PROCESSORS = {
    "BertProcessing",
    "ByteLevel",
    "RobertaProcessing",
}

# Pre-token regex for which the intra-gap cut points below were verified.
_INTRA_SPLIT_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)
# ASCII letters only: Python and Oniguruma agree on them for \p{L}.
_INTRA_CUT = re.compile(r"(?<=[A-Za-z])(?= [A-Za-z])|(?<=\n)(?=[A-Za-z])")

_plans = weakref.WeakKeyDictionary()
_segment_encoders = weakref.WeakKeyDictionary()
_prefix_caches = weakref.WeakKeyDictionary()
# None: not yet checked; False: encode_batch consumed only one CPU (rayon
# disabled, e.g. after a fork). The PID prevents inheriting the parent's result.
_parallel_pid = os.getpid()
_parallel_ok = None


def _pre_tokenizer_safe(cfg):
    if cfg is None:
        return True
    if cfg.get("type") == "Sequence":
        return all(_pre_tokenizer_safe(c) for c in cfg.get("pretokenizers", []))
    return cfg.get("type") in _SAFE_PRE_TOKENIZERS


def _template_post_processor_safe(cfg):
    sequences = 0
    for item in cfg.get("single", []):
        if not isinstance(item, dict) or len(item) != 1:
            return False
        if isinstance(item.get("SpecialToken"), dict):
            continue
        sequence = item.get("Sequence")
        if not isinstance(sequence, dict) or sequence.get("id") != "A":
            return False
        sequences += 1
    return sequences == 1


def _post_processor_safe(cfg):
    if cfg is None:
        return True
    processor_type = cfg.get("type")
    if processor_type == "Sequence":
        return all(_post_processor_safe(c) for c in cfg.get("processors", []))
    if processor_type == "TemplateProcessing":
        return _template_post_processor_safe(cfg)
    return processor_type in _ID_PRESERVING_POST_PROCESSORS


def _intra_cut_safe(cfg):
    pre = cfg.get("pre_tokenizer") or {}
    subs = pre.get("pretokenizers") if pre.get("type") == "Sequence" else None
    if not subs or len(subs) != 2:
        return False
    split, bl = subs
    model = cfg.get("model") or {}
    return (
        cfg.get("normalizer") is None
        and split.get("type") == "Split"
        and split.get("pattern") == {"Regex": _INTRA_SPLIT_REGEX}
        and split.get("behavior") == "Isolated"
        and not split.get("invert")
        and bl.get("type") == "ByteLevel"
        and not bl.get("add_prefix_space")
        and not bl.get("use_regex")
        and model.get("type") == "BPE"
        and model.get("dropout") is None
    )


def _alternation(tokens):
    if not tokens:
        return None
    # Longest first: Python's leftmost-first alternation then equals the
    # backend's leftmost-longest added-token match.
    alts = sorted(set(tokens), key=len, reverse=True)
    return re.compile("|".join(re.escape(t) for t in alts))


def _build_plan(tokenizer):
    """Return (backend, specials_added, pattern, normalized_pattern, intra)
    or None."""
    try:
        from tokenizers import Tokenizer
        from transformers import PreTrainedTokenizerBase
    except ImportError:
        return None
    backend = getattr(tokenizer, "_tokenizer", None)
    # Alternative engines (e.g. fastokens) own their encoding/parallelism and
    # need not implement the HF backend/postprocessor interfaces below.
    if not getattr(tokenizer, "is_fast", False) or not isinstance(backend, Tokenizer):
        return None
    if not hasattr(backend, "encode_batch") or not hasattr(backend, "to_str"):
        return None
    # Only the stock HF fast path: encode -> _encode_plus -> backend.encode_batch.
    if type(tokenizer).encode is not PreTrainedTokenizerBase.encode:
        return None
    if "encode" in vars(tokenizer) or "_encode_plus" in vars(tokenizer):
        return None
    enc_plus = type(tokenizer)._encode_plus
    if enc_plus.__module__ != "transformers.tokenization_utils_tokenizers":
        return None
    if getattr(tokenizer, "split_special_tokens", False):
        return None
    try:
        cfg = json.loads(backend.to_str())
    except Exception:
        return None
    if not _pre_tokenizer_safe(cfg.get("pre_tokenizer")):
        return None
    if not _post_processor_safe(cfg.get("post_processor")):
        return None
    added = backend.get_added_tokens_decoder().values()
    if any(t.lstrip or t.rstrip or t.single_word for t in added):
        return None
    raw = [t.content for t in added if not t.normalized and t.content]
    normed = [t.content for t in added if t.normalized and t.content]
    pattern = _alternation(raw)
    # Normalized added tokens are matched on normalized text in a second pass.
    # Without a normalizer that text is the original, so their ends are cut
    # points too; with one, only the first-pass (raw) tokens are used.
    npattern = _alternation(normed) if backend.normalizer is None else None
    intra = _INTRA_CUT if _intra_cut_safe(cfg) else None
    if pattern is None and npattern is None and intra is None:
        return None
    pp = backend.post_processor
    specials_added = pp.num_special_tokens_to_add(False) if pp is not None else 0
    return backend, specials_added, pattern, npattern, intra


def _plan_for(tokenizer):
    try:
        return _plans[tokenizer]
    except KeyError:
        pass
    except TypeError:
        return _build_plan(tokenizer)
    plan = _build_plan(tokenizer)
    _plans[tokenizer] = plan
    return plan


def _added_spans(text, pattern, npattern):
    """(start, end) of the backend's added-token matches (first pass, then
    second pass inside the gaps), in ascending order."""
    if pattern is None:
        if npattern is None:
            return []
        return [m.span() for m in npattern.finditer(text)]
    spans, pos = [], 0
    for m in pattern.finditer(text):
        if npattern is not None:
            spans.extend(m2.span() for m2 in npattern.finditer(text, pos, m.start()))
        spans.append(m.span())
        pos = m.end()
    if npattern is not None:
        spans.extend(m2.span() for m2 in npattern.finditer(text, pos))
    return spans


def split_prompt(text, pattern, npattern, intra=None, max_chunks=_MAX_CHUNKS):
    """Split text into at most ~max_chunks pieces at added-token ends and, if
    intra is given, at its matches strictly inside the gaps between them."""
    n = len(text)
    target = max(_MIN_CHUNK_CHARS, -(-n // max_chunks))
    chunks, start, pos = [], 0, 0
    for s, e in _added_spans(text, pattern, npattern) + [(n, n)]:
        # Gap [pos, s): both characters around an intra cut must lie in it.
        while intra is not None:
            m = intra.search(text, max(start + target, pos + 1), s)
            if m is None:
                break
            chunks.append(text[start : m.start()])
            start = m.start()
        if e - start >= target and e < n:
            chunks.append(text[start:e])
            start = e
        pos = e
    chunks.append(text[start:])
    return chunks


def _prefix_eq(a: str, b: str, end: int) -> bool:
    """Fast equality check on ``a[:end] == b[:end]`` with quick tail rejection."""
    if len(a) < end or len(b) < end:
        return False
    tail_start = max(0, end - 64)
    if a[tail_start:end] != b[tail_start:end]:
        return False
    return a[:end] == b[:end]


class _PromptPrefixCache:
    """Per-tokenizer incremental prefix cache at context-free added-token cuts.

    Only raw added tokens verified by ``_cuts_at`` (no other added token
    contains or overlaps them) are recorded as cut points. Because a HF fast
    tokenizer matches those tokens identically regardless of surrounding text
    and restarts normalizer/pre-tokenizer/BPE after every added token, reusing
    cached token IDs up to any matching cut point is bit-exact.
    """

    def __init__(self, plan):
        backend, _, pattern, _, _ = plan
        added = backend.get_added_tokens_decoder()
        all_tokens = [t.content for t in added.values() if t.content]
        self.raw_tokens = {
            t.content for t in added.values() if t.content and not t.normalized
        }
        self.all_tokens = all_tokens
        self.max_raw_len = max(map(len, self.raw_tokens), default=0)
        self.pattern = pattern
        self._safe_cut: dict[str, bool] = {}
        self.lock = threading.Lock()
        # key (int seq) -> (prefix_str, tail_str, cuts[(char_end, tok_end)], ids_list)
        # Splitting `text` into `prefix_str = text[:cuts[-1][0]]` and
        # `tail_str = text[cuts[-1][0]:]` lets the common multi-turn append path
        # verify the prefix via zero-copy `text.startswith(prefix_str)`.
        self.entries: OrderedDict[
            int, tuple[str, str, list[tuple[int, int]], list[int]]
        ] = OrderedDict()
        self.cached_tokens = 0
        self._next_key = 0

    def is_safe_raw_token(self, token: str) -> bool:
        if token not in self.raw_tokens:
            return False
        safe = self._safe_cut.get(token)
        if safe is None:
            safe = self._safe_cut[token] = _cuts_at(token, self.all_tokens)
        return safe

    def _safe_end_token(self, piece: str) -> bool:
        """Whether ``piece`` ends with a safe, context-independent raw added token."""
        if not piece or self.pattern is None or self.max_raw_len == 0:
            return False
        # Inspect the last `2 * max_raw_len` chars so a match right at the end
        # cannot be shadowed by an earlier match starting near the boundary.
        window = piece[-2 * self.max_raw_len :] if len(piece) > 2 * self.max_raw_len else piece
        last_match = None
        for m in self.pattern.finditer(window):
            last_match = m
        return (
            last_match is not None
            and last_match.end() == len(window)
            and self.is_safe_raw_token(last_match.group(0))
        )

    def split_tail_at_last_safe_cut(self, piece: str) -> list[str]:
        """Split ``piece`` after its last safe raw added token (if interior)."""
        if not piece or self.pattern is None or self.max_raw_len == 0:
            return [piece] if piece else []
        cut = None
        for m in self.pattern.finditer(piece):
            if m.end() < len(piece) and self.is_safe_raw_token(m.group(0)):
                cut = m.end()
        if cut is None:
            return [piece]
        return [piece[:cut], piece[cut:]]

    def lookup(
        self, text: str
    ) -> tuple[int, list[int], list[tuple[int, int]]] | None:
        """Return ``(cut_char, prefix_ids, prefix_cuts)`` for the longest match.

        ``prefix_ids`` is an owned list safe for the caller to extend or return.
        """
        best_char = 0
        best_entry = None
        best_tok = 0
        best_cuts_len = 0
        text_len = len(text)
        with self.lock:
            for key in reversed(self.entries):
                prefix_str, tail_str, cuts, prev_ids = self.entries[key]
                if not cuts:
                    continue
                last_char, last_tok = cuts[-1]
                # Exact repeat fast path: zero-copy tail check + C memcmp prefix.
                if (
                    text_len == last_char + len(tail_str)
                    and text.endswith(tail_str)
                    and text.startswith(prefix_str)
                ):
                    self.entries.move_to_end(key)
                    return text_len, prev_ids.copy(), list(cuts)
                # Common multi-turn append fast path: zero-copy `startswith`.
                if last_char > best_char and text.startswith(prefix_str):
                    self.entries.move_to_end(key)
                    return last_char, prev_ids[:last_tok], list(cuts)
                # Quick reject if even the first cut doesn't match.
                first_char = cuts[0][0]
                if text_len < first_char or not _prefix_eq(text, prefix_str, first_char):
                    continue
                lo, hi, hit = 0, len(cuts) - 2, 0
                while lo <= hi:
                    mid = (lo + hi) // 2
                    c_end = cuts[mid][0]
                    if _prefix_eq(text, prefix_str, c_end):
                        hit = mid
                        lo = mid + 1
                    else:
                        hi = mid - 1
                c_end, t_end = cuts[hit]
                if c_end > best_char:
                    best_char = c_end
                    best_entry = (key, prev_ids, cuts)
                    best_tok = t_end
                    best_cuts_len = hit + 1
            if best_entry is not None:
                key, prev_ids, cuts = best_entry
                self.entries.move_to_end(key)
                return best_char, prev_ids[:best_tok], list(cuts[:best_cuts_len])
        return None

    def record(
        self,
        text: str,
        cuts: list[tuple[int, int]],
        ids: list[int],
    ) -> None:
        if not cuts or len(ids) > _PREFIX_CACHE_MAX_TOKENS:
            return
        if len(cuts) > _PREFIX_CACHE_MAX_CUTS:
            # Keep every second older cut and keep dense cuts near the tail.
            keep_tail = _PREFIX_CACHE_MAX_CUTS // 2
            head = cuts[:-keep_tail:2]
            cuts = head + cuts[-keep_tail:]
        last_char = cuts[-1][0]
        prefix_str = text[:last_char]
        tail_str = text[last_char:]
        ids_copy = ids.copy()
        with self.lock:
            self._next_key += 1
            self.entries[self._next_key] = (prefix_str, tail_str, cuts, ids_copy)
            self.cached_tokens += len(ids_copy)
            while (
                len(self.entries) > _PREFIX_CACHE_MAX_ENTRIES
                or self.cached_tokens > _PREFIX_CACHE_MAX_TOKENS
            ) and len(self.entries) > 1:
                _, (_, _, _, old_ids) = self.entries.popitem(last=False)
                self.cached_tokens -= len(old_ids)


def _prefix_cache_for(tokenizer, plan) -> _PromptPrefixCache | None:
    if plan[2] is None:
        return None
    try:
        cache = _prefix_caches.get(tokenizer)
    except TypeError:
        return None
    if cache is None:
        cache = _PromptPrefixCache(plan)
        _prefix_caches[tokenizer] = cache
    return cache


def parallel_prompt_encode(tokenizer, text, encode_kwargs=None):
    """Drop-in for ``tokenizer.encode(text, **encode_kwargs)``."""
    global _parallel_ok, _parallel_pid
    pid = os.getpid()
    if pid != _parallel_pid:
        _parallel_pid = pid
        _parallel_ok = None
    encode_kwargs = encode_kwargs or {}
    min_chars = envs.SGLANG_PARALLEL_PROMPT_ENCODE_MIN_CHARS.get()
    cache_min_chars = min(_PREFIX_CACHE_MIN_CHARS, min_chars)
    if (
        _parallel_ok is False
        or not envs.SGLANG_PARALLEL_PROMPT_ENCODE.get()
        or not isinstance(text, str)
        or len(text) < cache_min_chars
        or set(encode_kwargs) - {"add_special_tokens"}
    ):
        return tokenizer.encode(text, **encode_kwargs)
    plan = _plan_for(tokenizer)
    if plan is None:
        return tokenizer.encode(text, **encode_kwargs)
    backend, specials_added, pattern, npattern, intra = plan
    if encode_kwargs.get("add_special_tokens", True) and specials_added:
        return tokenizer.encode(text, **encode_kwargs)
    if (
        backend.truncation is not None
        or backend.padding is not None
        or backend.encode_special_tokens
    ):
        return tokenizer.encode(text, **encode_kwargs)

    prefix_cache = _prefix_cache_for(tokenizer, plan)
    if prefix_cache is not None and (_parallel_ok is not None or len(text) < min_chars):
        hit = prefix_cache.lookup(text)
        if hit is not None:
            cut_char, ids, cuts = hit
            if cut_char == len(text):
                return ids
            suffix = text[cut_char:]
            suffix_chunks = (
                split_prompt(suffix, pattern, npattern, intra)
                if len(suffix) >= min_chars
                else [suffix]
            )
            if suffix_chunks:
                tail_split = prefix_cache.split_tail_at_last_safe_cut(
                    suffix_chunks[-1]
                )
                suffix_chunks = suffix_chunks[:-1] + tail_split
            encodings = backend.encode_batch(suffix_chunks, add_special_tokens=False)
            char_pos = cut_char
            tok_pos = len(ids)
            for piece, enc in zip(suffix_chunks, encodings):
                piece_ids = enc.ids
                ids.extend(piece_ids)
                char_pos += len(piece)
                tok_pos += len(piece_ids)
                if prefix_cache._safe_end_token(piece):
                    cuts.append((char_pos, tok_pos))
            prefix_cache.record(text, cuts, ids)
            return ids

    if len(text) < min_chars:
        if prefix_cache is not None:
            tail_split = prefix_cache.split_tail_at_last_safe_cut(text)
            if len(tail_split) == 2:
                ids0 = backend.encode(tail_split[0], add_special_tokens=False).ids
                ids1 = backend.encode(tail_split[1], add_special_tokens=False).ids
                ids = ids0 + ids1
                cuts = [(len(tail_split[0]), len(ids0))]
                if prefix_cache._safe_end_token(tail_split[1]):
                    cuts.append((len(text), len(ids)))
                prefix_cache.record(text, cuts, ids)
                return ids
        return tokenizer.encode(text, **encode_kwargs)

    chunks = split_prompt(text, pattern, npattern, intra)
    if len(chunks) < 2:
        return tokenizer.encode(text, **encode_kwargs)
    if prefix_cache is not None:
        tail_split = prefix_cache.split_tail_at_last_safe_cut(chunks[-1])
        chunks = chunks[:-1] + tail_split

    check = _parallel_ok is None
    if check:
        w0, c0 = time.perf_counter(), time.process_time()
    encodings = backend.encode_batch(chunks, add_special_tokens=False)
    if check:
        wall, cpu = time.perf_counter() - w0, time.process_time() - c0
        # Rayon worker CPU adds up well beyond wall time. Serial stays near 1.0;
        # 1.5 leaves headroom for scheduler and measurement noise.
        _parallel_ok = not (wall > 0.005 and cpu < 1.5 * wall)
        if not _parallel_ok:
            logger.warning(
                "parallel_prompt_encode: tokenizers encode_batch runs serially in "
                "this process (TOKENIZERS_PARALLELISM off or process forked after "
                "tokenizers used its pool); using the original encode."
            )
    ids = list(chain.from_iterable(e.ids for e in encodings))
    if prefix_cache is not None and _parallel_ok is not False:
        cuts = []
        char_pos = 0
        tok_pos = 0
        for piece, enc in zip(chunks, encodings):
            char_pos += len(piece)
            tok_pos += len(enc.ids)
            if prefix_cache._safe_end_token(piece):
                cuts.append((char_pos, tok_pos))
        prefix_cache.record(text, cuts, ids)
    return ids


def _cuts_at(token, added_tokens):
    """Whether encoding the whole prompt matches ``token`` wherever a renderer
    put it, whatever text surrounds it: no added token contains it, and none
    can begin in the text before it and end inside it."""
    prefixes = tuple(token[:i] for i in range(1, len(token) + 1))
    return not any(
        (other != token and token in other) or other[1:].endswith(prefixes)
        for other in added_tokens
    )


class _SegmentEncoder:
    def __init__(self, plan):
        (
            self.backend,
            self.specials_added,
            self.pattern,
            self.npattern,
            self.intra,
        ) = plan
        added = self.backend.get_added_tokens_decoder()
        self.added_tokens = [t.content for t in added.values() if t.content]
        self.raw_ids = {
            t.content: i for i, t in added.items() if t.content and not t.normalized
        }
        self.max_cut_len = max(map(len, self.raw_ids), default=0)
        self.cuts = {}
        self.lock = threading.Lock()
        self.cache = OrderedDict()
        self.cached_tokens = 0

    def cut_id(self, segment):
        token_id = self.raw_ids.get(segment)
        if token_id is None:
            return None
        cuts = self.cuts.get(segment)
        if cuts is None:
            cuts = self.cuts[segment] = _cuts_at(segment, self.added_tokens)
        return token_id if cuts else None

    def encode(self, segments):
        layout, run = [], []
        for segment in segments:
            if len(segment) <= self.max_cut_len:
                token_id = self.cut_id(segment)
                if token_id is not None:
                    if run:
                        layout.append("".join(run))
                        run = []
                    layout.append(token_id)
                    continue
            if segment:
                run.append(segment)
        if run:
            layout.append("".join(run))

        texts = [item for item in layout if isinstance(item, str)]
        known = {}
        with self.lock:
            for text in texts:
                ids = self.cache.get(text)
                if ids is not None:
                    self.cache.move_to_end(text)
                    known[text] = ids
        missing = list(dict.fromkeys(text for text in texts if text not in known))
        if missing:
            known.update(self._encode(missing))

        ids = []
        for item in layout:
            if isinstance(item, str):
                ids.extend(known[item])
            else:
                ids.append(item)
        return ids

    def _encode(self, texts):
        min_chars = envs.SGLANG_PARALLEL_PROMPT_ENCODE_MIN_CHARS.get()
        chunks, counts = [], []
        for text in texts:
            pieces = (
                split_prompt(text, self.pattern, self.npattern, self.intra)
                if len(text) >= min_chars
                else [text]
            )
            chunks.extend(pieces)
            counts.append(len(pieces))
        encodings = self.backend.encode_batch(chunks, add_special_tokens=False)
        encoded, start = {}, 0
        for text, count in zip(texts, counts):
            encoded[text] = tuple(
                chain.from_iterable(e.ids for e in encodings[start : start + count])
            )
            start += count

        with self.lock:
            for text, ids in encoded.items():
                if (
                    text not in self.cache
                    and len(ids) <= _SEGMENT_CACHE_MAX_ENTRY_TOKENS
                ):
                    self.cache[text] = ids
                    self.cached_tokens += len(ids)
            while self.cached_tokens > _SEGMENT_CACHE_MAX_TOKENS:
                self.cached_tokens -= len(self.cache.popitem(last=False)[1])
        return encoded


def _segment_encoder_for(tokenizer):
    try:
        return _segment_encoders[tokenizer]
    except KeyError:
        pass
    except TypeError:
        return None
    plan = _plan_for(tokenizer)
    encoder = None if plan is None else _SegmentEncoder(plan)
    _segment_encoders[tokenizer] = encoder
    return encoder


def encode_prompt_segments(tokenizer, segments, encode_kwargs=None):
    """Drop-in for ``parallel_prompt_encode(tokenizer, "".join(segments),
    encode_kwargs)``."""
    encode_kwargs = encode_kwargs or {}
    encoder = None
    if envs.SGLANG_PARALLEL_PROMPT_ENCODE.get() and not (
        set(encode_kwargs) - {"add_special_tokens"}
    ):
        encoder = _segment_encoder_for(tokenizer)
    if (
        encoder is None
        or (encode_kwargs.get("add_special_tokens", True) and encoder.specials_added)
        or encoder.backend.truncation is not None
        or encoder.backend.padding is not None
        or encoder.backend.encode_special_tokens
    ):
        return parallel_prompt_encode(tokenizer, "".join(segments), encode_kwargs)
    return encoder.encode(segments)
