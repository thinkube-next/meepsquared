# Copyright Alejandro Martínez Corriá and the Thinkube contributors
# SPDX-License-Identifier: Apache-2.0

"""Choosing among candidates written after one shared text: a causal language model with LoRA and a head that
scores each candidate (TrainingJob(task="choice"), see meepsquared._choice_job).

A row is one question:

- "prompt": the shared text, a string (one user message), or a list of chat
  messages whose last one is a user message;
- "candidates": K >= 2 strings; candidate c is appended to the content of the
  last user message;
- "target": K numbers of at least 0 that sum to 1, the probability the
  training moves the scores towards;
- "right": K booleans, which candidates are right (a milestone counts how
  often the top candidate is one of them);
- "group": optional, a text that groups the rows of a milestone's score;
- the field recipe.train_group_column names, when it names one: a text that
  groups the training rows' loss (encoded as "train_group").

A row is encoded once (encode): the chat template is rendered with the last
user message's content followed by "\\x00" and the generation prompt; the
text before the marker is the shared text, and each candidate followed by the
text after the marker is that candidate's own. The score of a candidate comes
from the final hidden state of the last token of shared + own.

Reading (Chooser.pack_leaves): several questions are read together, a pack.
Their shared texts are read in one forward pass with the cache on,
left-padded to the longest, each from position 0: the real tokens of every
question end at the same place, so that a sliding-window layer, which keeps
the last tokens of the cache, keeps the real ones. Their candidates are then
read in passes (candidate_passes): in a pass, each question's row of the
cache once, and after it the question's candidates one after another, at
the positions after its shared text. A mask for each kind of layer (full or
sliding window, by the real positions) lets each candidate token see its
own shared text and the tokens of its own candidate before it, nothing
else; so a candidate's score does not depend on what it is read with, and a
pack gives the losses one question at a time gives, up to float rounding. A
pass holds rows x (the longest shared text + its longest row of candidate
tokens) tokens, at most pass_tokens, and a shared pass rows x the longest
shared text; a question whose candidates do not fit is read in several
passes, and a longer one alone. When training, each decoder layer runs under
torch.utils.checkpoint (non-reentrant): the backward pass reads a layer again
instead of keeping its activations, so a pass holds one layer's activations
at a time, and a long question fits where its whole reading would not. The language
model runs under bf16 autocast on a GPU; the head runs in float32.

The head ("set", the set head, or "scalar"): a LayerNorm and a
linear score; "set" adds an attention over the candidates of the question,
whose change starts at 0. The loss of a question is the cross-entropy of the
softmax of its scores against its target, over all its candidates.

What is saved (save, load): the adapter in PEFT's format, the head
(HEAD_FILE) and CONFIG_FILE, the head kind and the model.
"""

import contextlib
import copy
import json
import math
import os
import statistics
from pathlib import Path
from typing import Callable, Optional

import torch
from torch import nn

HEADS = ("set", "scalar")
# The none output's probability above which a question's answer is its none candidate
NONE_THRESHOLD = 0.5
# The set attention's width and heads
SET_WIDTH = 128
SET_HEADS = 4
# The files of a saved chooser, beside the adapter's
HEAD_FILE, CONFIG_FILE = "head.safetensors", "choice.json"
# The files of a preprocessing folder (see preprocess), beside meepsquared._preprocess's key and report
TRAIN_FILE, EVAL_FILE = "train.jsonl", "eval.jsonl"
# A milestone's answers
ANSWERS = "answers.jsonl"
# How far a target's sum may be from 1
SUM_TOLERANCE = 1e-6
# The marker the last user message's content ends with when the chat template is rendered
MARKER = "\x00"
# The shape of a preprocessed folder's files and report; part of its key, so a folder of another shape is not read
FORMAT = 3
# The prefix of the head's parameters among the trainable ones, in a saved state
HEAD_PREFIX = "head."
# The keys of a start_from file, and of each parameter's optimizer state in it
START_KEYS = ("examples", "trainable", "optimizer")
ADAM_KEYS = ("step", "exp_avg", "exp_avg_sq")
# The language models' modules a choice adapter leaves out (their names contain one of these)
TOWERS = ("vision", "audio", "image")
GROUP = "all"


# The rows

def read_rows(data, where: str) -> tuple:
    """(rows, source): the rows of a .jsonl or .parquet file, or of a list of such files, in their order."""
    if isinstance(data, (list, tuple)):
        if not data:
            raise ValueError(f"{where}: an empty list of files")
        rows, sources = [], []
        for item in data:
            if not isinstance(item, (str, os.PathLike)):
                raise ValueError(f"{where}: a list holds files, not {type(item).__name__}")
            part, source = read_rows(item, where)
            rows += part
            sources.append(source)
        return rows, " + ".join(sources)
    if not isinstance(data, (str, os.PathLike)):
        raise ValueError(f"{where}: a .jsonl or .parquet file, or a list of them, not {type(data).__name__}")
    path = Path(data)
    if not path.is_file():
        raise FileNotFoundError(f"{where}: no file {path}")
    if path.suffix.lower() == ".jsonl":
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    elif path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq

        rows = pq.read_table(str(path)).to_pylist()
    else:
        raise ValueError(f"{where}: {path} is not a .jsonl or .parquet file")
    if not rows:
        raise ValueError(f"{where}: {path} has no rows")
    return rows, path.name


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def check_row(row, i: int, where: str, target: bool, right: bool, none: bool = False) -> None:
    """Refuse a row that is not a question as the module's docstring says; `target`, `right` and `none` say which of
    those fields the row must have."""
    at = f"{where} row {i}"
    if not isinstance(row, dict):
        raise ValueError(f"{at}: a row is a mapping, not {type(row).__name__}")
    prompt = row.get("prompt")
    if isinstance(prompt, list):
        if not prompt or not all(isinstance(m, dict) and isinstance(m.get("role"), str)
                                 and isinstance(m.get("content"), str) for m in prompt):
            raise ValueError(f"{at}: 'prompt' as a list must be chat messages, each with a role and a text content")
        if prompt[-1]["role"] != "user":
            raise ValueError(f"{at}: the last message of 'prompt' must be a user message, not {prompt[-1]['role']!r}")
    elif not isinstance(prompt, str) or not prompt:
        raise ValueError(f"{at}: 'prompt' must be a text or a list of chat messages")
    candidates = row.get("candidates")
    if not isinstance(candidates, list) or len(candidates) < 2 or not all(
            isinstance(c, str) and c for c in candidates):
        raise ValueError(f"{at}: 'candidates' must be a list of at least 2 texts")
    texts = [prompt] if isinstance(prompt, str) else [m["content"] for m in prompt]
    if any(MARKER in t for t in texts + candidates):
        raise ValueError(f"{at}: the texts hold the character \\x00, which marks where the candidate is written")
    k = len(candidates)
    given = row.get("target")
    if given is None:
        if target:
            raise ValueError(f"{at}: 'target' is required, {k} numbers of at least 0 that sum to 1")
    elif not isinstance(given, list) or len(given) != k or not all(_number(x) and x >= 0 for x in given):
        raise ValueError(f"{at}: 'target' must be {k} numbers of at least 0, one per candidate")
    elif abs(sum(given) - 1) > SUM_TOLERANCE:
        raise ValueError(f"{at}: 'target' sums to {sum(given)!r}, not 1")
    marks = row.get("right")
    if marks is None:
        if right:
            raise ValueError(f"{at}: 'right' is required, {k} booleans saying which candidates are right")
    elif not isinstance(marks, list) or len(marks) != k or not all(isinstance(x, bool) for x in marks):
        raise ValueError(f"{at}: 'right' must be {k} booleans, one per candidate")
    if row.get("group") is not None and not isinstance(row["group"], str):
        raise ValueError(f"{at}: 'group' must be a text")
    index = row.get("none")
    if index is None:
        if none:
            raise ValueError(f"{at}: 'none' is required with the head's none output: the index of the candidate that "
                             "says no candidate applies")
    elif isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < k:
        raise ValueError(f"{at}: 'none' must be the index of one of the {k} candidates, not {index!r}")


def encode(tokenizer, row: dict, group_column: Optional[str] = None) -> dict:
    """The row's tokens: the shared ones and each candidate's own (see the module's docstring), and its target, right
    candidates and group as given; with group_column, that field's text as "train_group"."""
    prompt = row["prompt"]
    messages = ([{"role": "user", "content": prompt}] if isinstance(prompt, str)
                else [dict(m) for m in prompt])
    messages[-1]["content"] = messages[-1]["content"] + MARKER
    full = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    parts = full.split(MARKER)
    if len(parts) != 2:
        raise ValueError(f"the chat template wrote the marker of the candidate {len(parts) - 1} times, not once")
    before, after = parts
    shared = tokenizer(before, add_special_tokens=False)["input_ids"]
    own = [tokenizer(c + after, add_special_tokens=False)["input_ids"] for c in row["candidates"]]
    if not shared or not all(own):
        raise ValueError("a question's shared text or a candidate makes no tokens")
    encoded = {"shared": shared, "own": own, "target": row.get("target"), "right": row.get("right"),
               "group": row.get("group"), "none": row.get("none")}
    if group_column is not None:
        encoded["train_group"] = row[group_column]
    return encoded


def check_group(row, i: int, where: str, group_column: str) -> None:
    """Refuse a row without a text in the field recipe.train_group_column names."""
    value = row.get(group_column)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{where} row {i}: recipe.train_group_column is {group_column!r}, and the row has no text "
                         f"in {group_column!r} (it has {value!r})")


def read_encoded(data, tokenizer, where: str, target: bool, right: bool, none: bool = False,
                 group_column: Optional[str] = None) -> tuple:
    """(encoded rows, source) of `data` (see read_rows), each row checked; `data` may also be a list of rows. With
    group_column every row must have a text in that field (see check_group)."""
    if isinstance(data, list) and data and all(isinstance(r, dict) for r in data):
        rows, source = data, "the rows given"
    else:
        rows, source = read_rows(data, where)
    encoded = []
    for i, row in enumerate(rows):
        check_row(row, i, where, target, right, none)
        if group_column is not None:
            check_group(row, i, where, group_column)
        try:
            encoded.append(encode(tokenizer, row, group_column))
        except ValueError as error:
            raise ValueError(f"{where} row {i}: {error}") from error
    return encoded, source


def tokens_read(row: dict) -> int:
    """The tokens the model reads for a question: the shared ones once, and every candidate's own."""
    return len(row["shared"]) + sum(len(o) for o in row["own"])


# The head and the model

def packs(rows: list, pass_tokens) -> list:
    """The questions `rows` (encoded rows) in packs read together (see the module's docstring), as lists of their
    indices: the rows taken in order of their shared texts' length, longest first, each pack as many as fit in
    pass_tokens once left-padded to its longest; a row longer than pass_tokens is a pack alone."""
    order = sorted(range(len(rows)), key=lambda i: -len(rows[i]["shared"]))
    found = []
    for i in order:
        if found and (len(found[-1]) + 1) * len(rows[found[-1][0]]["shared"]) <= pass_tokens:
            found[-1].append(i)
        else:
            found.append([i])
    return found


def candidate_passes(owns: list, longest: int, per_pass, pass_tokens) -> list:
    """The candidates of a pack's questions in passes (see the module's docstring). owns: each question's
    candidates' own tokens; longest: the pack's longest shared text. A pass is a list of (question, its candidates'
    indices); it holds len(pass) x (longest + its longest question's candidate tokens) tokens, at most pass_tokens,
    and at most per_pass candidates of a question (None: no limit). A question's candidates are taken in order, as
    many together as fit; a candidate that does not fit with any other is read alone."""
    found, current, width = [], [], 0
    for q, question in enumerate(owns):
        chunks, chunk, tokens = [], [], 0
        for c, own in enumerate(question):
            if chunk and ((per_pass is not None and len(chunk) >= per_pass)
                          or longest + tokens + len(own) > pass_tokens):
                chunks.append((chunk, tokens))
                chunk, tokens = [], 0
            chunk.append(c)
            tokens += len(own)
        chunks.append((chunk, tokens))
        for chunk, tokens in chunks:
            if current and (len(current) + 1) * (longest + max(width, tokens)) <= pass_tokens:
                current.append((q, chunk))
                width = max(width, tokens)
            else:
                if current:
                    found.append(current)
                current, width = [(q, chunk)], tokens
    found.append(current)
    return found


def pack_reading(rows: list, per_pass, pass_tokens) -> dict:
    """What reading the questions `rows` in packs costs (see packs and candidate_passes): "tokens", the padded tokens
    the forward passes read (each shared pass's rows x its longest, each candidate pass's rows x its longest row of
    candidate tokens); "passes", the forward passes; "questions"; "largest", the most tokens a pass holds, the shared
    texts it reads after included (what its memory grows with). The plan prices a GPU's share of an update by these."""
    tokens = count = largest = 0
    for pack in packs(rows, pass_tokens):
        longest = len(rows[pack[0]]["shared"])
        tokens += longest * len(pack)
        largest = max(largest, longest * len(pack))
        count += 1
        owns = [rows[i]["own"] for i in pack]
        for group in candidate_passes(owns, longest, per_pass, pass_tokens):
            width = max(sum(len(owns[q][c]) for c in chunk) for q, chunk in group)
            tokens += len(group) * width
            largest = max(largest, len(group) * (longest + width))
            count += 1
    return {"tokens": tokens, "passes": count, "questions": len(rows), "largest": largest}


def set_attention_name(layer: int) -> str:
    """The module name of the set head's attention layer `layer` (1-based): the first keeps the name a saved state of
    one layer has."""
    return "set_attention" if layer == 1 else f"set_attention_{layer}"


def build_head(hidden: int, kind: str, set_layers: int = 1, none_output: bool = False) -> nn.ModuleDict:
    """The head of `kind` for states of `hidden` dimensions, its modules named as a saved state names them; the set
    head with `set_layers` attention layers over the candidates; with `none_output`, a separate output of the
    probability that no candidate applies (see none_logit), which starts at 0.5."""
    if kind not in HEADS:
        raise ValueError(f"the head is one of {HEADS}, not {kind!r}")
    if set_layers < 1 or (kind != "set" and set_layers != 1):
        raise ValueError(f"set_layers is 1 or more, and only the set head has more than 1, not {set_layers}")
    modules = {"norm": nn.LayerNorm(hidden), "scalar": nn.Linear(hidden, 1)}
    if kind == "set":
        # In this order, a one-layer head's: the optimizer takes the head's parameters in named_parameters() order
        modules["set_project"] = nn.Linear(hidden + 1, SET_WIDTH)
        for layer in range(1, set_layers + 1):
            modules[set_attention_name(layer)] = nn.MultiheadAttention(SET_WIDTH, SET_HEADS, dropout=0.0,
                                                                       batch_first=True)
        modules["set_output"] = nn.Linear(SET_WIDTH, 1)
    if none_output:
        modules["none_output"] = nn.Linear(2 * (SET_WIDTH if kind == "set" else hidden), 1)
    head = nn.ModuleDict(modules)
    nn.init.normal_(head["scalar"].weight, std=0.02)
    nn.init.zeros_(head["scalar"].bias)
    if kind == "set":
        nn.init.zeros_(head["set_output"].weight)
        nn.init.zeros_(head["set_output"].bias)
    if none_output:
        nn.init.zeros_(head["none_output"].weight)
        nn.init.zeros_(head["none_output"].bias)
    return head


def outputs(head: nn.ModuleDict, leaves: torch.Tensor) -> tuple:
    """(scores, states) of the candidates of one question from their last states: the scalar score, plus with "set"
    the change its attention layers over the candidates make, each over the previous one's output; the states are
    what the none output reads, the set head's last ones or the normed last states. In float32."""
    with torch.autocast(leaves.device.type, enabled=False):
        h = head["norm"](leaves.float())
        z = head["scalar"](h).squeeze(-1)
        states = h
        if "set_project" in head:
            log_k = torch.full((len(h), 1), math.log(len(h)), device=h.device)
            u = head["set_project"](torch.cat([h, log_k], dim=-1))[None]
            layer = 1
            while set_attention_name(layer) in head:
                mixed, _ = head[set_attention_name(layer)](u, u, u, need_weights=False)
                u = torch.tanh(u + mixed)
                layer += 1
            z = z + head["set_output"](u).squeeze(-1)[0]
            states = u[0]
    return z, states


def scores(head: nn.ModuleDict, leaves: torch.Tensor) -> torch.Tensor:
    """The head's scores of the candidates of one question (see outputs)."""
    return outputs(head, leaves)[0]


def none_logit(head: nn.ModuleDict, states: torch.Tensor, none: int) -> torch.Tensor:
    """The logit of the probability that no candidate applies: the none output on the none candidate's state beside
    the largest of the other candidates' states, feature by feature."""
    others = torch.cat([states[:none], states[none + 1:]])
    with torch.autocast(states.device.type, enabled=False):
        return head["none_output"](torch.cat([states[none], others.max(0).values]).float()).squeeze(-1)


def choice_loss(head: nn.ModuleDict, z: torch.Tensor, states: torch.Tensor, target: list,
                none: Optional[int]) -> torch.Tensor:
    """The loss of one question. Without a none output: -(target * log_softmax(z)).sum() over all candidates. With
    it: the binary cross-entropy of the none output against the none candidate's target mass t, plus
    -(target * log_softmax(z)).sum() over the other candidates, whose target sums to 1 - t: the cross-entropy of
    the choice among them given that one applies, weighted by 1 - t, 0 when t is 1."""
    t = torch.tensor(target, device=z.device, dtype=z.dtype)
    if "none_output" not in head:
        return -(t * z.log_softmax(-1)).sum()
    if none is None:
        raise ValueError("the head has a none output, and the question names no none candidate")
    keep = [i for i in range(len(target)) if i != none]
    n = none_logit(head, states, none)
    return (nn.functional.binary_cross_entropy_with_logits(n, t[none])
            - (t[keep] * z[keep].log_softmax(-1)).sum())


def choose(head: nn.ModuleDict, z: torch.Tensor, states: torch.Tensor, none: Optional[int]) -> tuple:
    """(the chosen candidate, its probability). Without a none output: the softmax's top candidate. With it: the
    none candidate when the none output's probability is above 0.5, else the top of the other candidates, its
    probability times the probability that one applies."""
    if "none_output" not in head:
        p = z.softmax(-1)
        best = int(p.argmax())
        return best, float(p[best])
    if none is None:
        raise ValueError("the head has a none output, and the question names no none candidate")
    p_none = float(torch.sigmoid(none_logit(head, states, none)))
    if p_none > NONE_THRESHOLD:
        return none, p_none
    keep = [i for i in range(len(z)) if i != none]
    p = z[keep].softmax(-1)
    best = int(p.argmax())
    return keep[best], (1 - p_none) * float(p[best])


def probabilities(head: nn.ModuleDict, z: torch.Tensor, states: torch.Tensor, none: Optional[int]) -> list:
    """Each candidate's probability, as choose weighs them. Without a none output: the softmax. With it: the none
    candidate's is the none output's probability, and each other's its softmax among them times the probability
    that one applies."""
    if "none_output" not in head:
        return [float(x) for x in z.float().softmax(-1)]
    if none is None:
        raise ValueError("the head has a none output, and the question names no none candidate")
    p_none = float(torch.sigmoid(none_logit(head, states, none)))
    keep = [i for i in range(len(z)) if i != none]
    p = z[keep].float().softmax(-1)
    out = [0.0] * len(z)
    out[none] = p_none
    for i, x in zip(keep, p):
        out[i] = (1 - p_none) * float(x)
    return out


class Chooser(nn.Module):
    """The language model with its adapter (a PEFT model), its decoder, and the head.

    peft and head are its modules; the decoder (the text model inside peft) is
    held apart, not registered twice. adapter_names: the adapter's parameters,
    by their PEFT names, in named_parameters() order.
    """

    def __init__(self, peft, decoder, head: nn.ModuleDict, kind: str, per_pass: int, pad_id: int,
                 pass_tokens: Optional[int] = None):
        super().__init__()
        self.peft = peft
        self.head = head
        object.__setattr__(self, "decoder", decoder)
        # per_pass None: no limit on a question's candidates in a pass; pass_tokens None: no limit on a pass
        self.kind, self.per_pass, self.pad_id, self.pass_tokens = kind, per_pass, pad_id, pass_tokens
        self.adapter_names = [n for n, p in peft.named_parameters() if p.requires_grad]
        if not self.adapter_names:
            raise ValueError("the adapter has no trainable parameters: no module matched the LoRA targets")
        parameters = dict(peft.named_parameters())
        # A plain list: the parameters are registered once, under peft
        self._adapter = [parameters[n] for n in self.adapter_names]
        base = peft.get_base_model()
        # Accelerate leaves a 4-bit model where it was loaded, by these attributes
        self.is_loaded_in_4bit = bool(getattr(base, "is_loaded_in_4bit", False))
        if getattr(base, "hf_device_map", None) is not None:
            self.hf_device_map = base.hf_device_map

    @property
    def device(self) -> torch.device:
        return next(self.decoder.parameters()).device

    def adapter(self) -> list:
        return list(self._adapter)

    def trainable(self) -> dict:
        """{name: parameter} of everything that trains: the adapter by its PEFT names, the head as head.<path>."""
        parameters = dict(self.peft.named_parameters())
        found = {n: parameters[n] for n in self.adapter_names}
        found.update({HEAD_PREFIX + n: p for n, p in self.head.named_parameters()})
        return found

    def forward(self, shared: list, own: list, target: list, grad: bool, none: Optional[int] = None) -> torch.Tensor:
        """The loss of one question (see question_loss)."""
        return self.question_loss(shared, own, target, grad, none)

    def _masks(self, pads: list, lengths: list, longest: int, rows: list, segment, relative):
        """The attention masks of a candidate pass (see the module's docstring), True where a query may attend: by
        layer type when the decoder has several, else one. rows: the pass's questions; segment and relative: each
        query's candidate within its row (-1 for padding) and its index in that candidate."""
        device = segment.device
        real = segment >= 0
        pad = torch.tensor([pads[b] for b in rows], device=device)
        length = torch.tensor([lengths[b] for b in rows], device=device)
        width = segment.shape[1]
        own = ((segment[:, :, None] == segment[:, None, :]) & (relative[:, None, :] <= relative[:, :, None])
               & real[:, :, None])
        # A padding query attends to itself, so that no row of the attention is empty
        own = own | (torch.eye(width, dtype=torch.bool, device=device)[None] & ~real[:, :, None])
        index = torch.arange(longest, device=device)
        full = torch.cat([(index[None, None, :] >= pad[:, None, None]) & real[:, :, None], own], dim=-1)[:, None]
        config = self.decoder.config
        kinds = getattr(config, "layer_types", None)
        masks = {}
        if kinds:
            for kind in set(kinds):
                if kind == "full_attention":
                    masks[kind] = full
                elif kind == "sliding_attention":
                    window = config.sliding_window
                    kept = min(longest, window - 1)
                    # The real position of each cached key the sliding layer kept, the last `kept` of the shared texts
                    position = longest - kept + torch.arange(kept, device=device)[None, :] - pad[:, None]
                    query = length[:, None] + relative
                    shared = ((position[:, None, :] >= 0) & (position[:, None, :] > query[:, :, None] - window)
                              & real[:, :, None])
                    near = own & ((relative[:, :, None] - relative[:, None, :] < window) | ~real[:, :, None])
                    masks[kind] = torch.cat([shared, near], dim=-1)[:, None]
                else:
                    raise ValueError(f"the decoder has layers of the kind {kind!r}, which a choice reading does not "
                                     "mask: it masks full_attention and sliding_attention")
        else:
            masks = None
        if getattr(config, "_attn_implementation", None) == "eager":
            # The eager attention adds its mask to the scores
            lowest = torch.finfo(next(self.decoder.parameters()).dtype).min
            convert = lambda m: torch.zeros(m.shape, device=device).masked_fill(~m, lowest)
            return {k: convert(m) for k, m in masks.items()} if masks is not None else convert(full)
        return masks if masks is not None else full

    @contextlib.contextmanager
    def _layer_checkpoints(self):
        """While in it, each decoder layer runs under torch.utils.checkpoint (non-reentrant): the backward pass reads
        a layer again instead of keeping its activations, so a pass holds one layer's activations at a time and each
        layer's input. A layer writes its keys and values into the cache; its entry is put back to what it was before
        the layer each time the layer runs, so that reading it again writes them once."""
        from torch.utils.checkpoint import checkpoint
        from transformers.cache_utils import Cache

        layers = getattr(self.decoder, "layers", None)
        if not isinstance(layers, nn.ModuleList):
            raise ValueError(f"{type(self.decoder).__name__} keeps no ModuleList of decoder layers in .layers, which "
                             "a choice training checkpoints one at a time")

        def wrap(index: int, forward: Callable) -> Callable:
            def checkpointed(*args, **kwargs):
                cache = kwargs.get("cache")
                if cache is None:
                    cache = next((a for a in args if isinstance(a, Cache)), None)
                if cache is None:
                    raise ValueError(f"decoder layer {index} was given no cache, which a choice "
                                     "reading passes to every layer")
                # A layer with no entry of its own (one that reads another layer's keys and values) writes none
                before = copy.copy(cache.layers[index]) if index < len(cache.layers) else None

                def run():
                    if before is not None:
                        cache.layers[index] = copy.copy(before)
                    return forward(*args, **kwargs)

                return checkpoint(run, use_reentrant=False)
            return checkpointed

        # A forward set on the layer itself (a hook's) is put back after, else the class's
        own = [layer.__dict__.get("forward") for layer in layers]
        for index, layer in enumerate(layers):
            layer.forward = wrap(index, layer.forward)
        try:
            yield
        finally:
            for layer, forward in zip(layers, own):
                if forward is None:
                    del layer.forward
                else:
                    layer.forward = forward

    def _pass(self, cache, pads: list, lengths: list, longest: int, questions: list, group: list) -> torch.Tensor:
        """The last states of the candidates of `group` ((question, candidates' indices) each), each question's
        candidates read one after another after its row of the shared cache (see the module's docstring), in the
        group's order."""
        device = self.device
        rows = [q for q, _ in group]
        c = copy.copy(cache)
        c.layers = [copy.copy(layer) for layer in cache.layers]
        c.batch_select_indices(torch.tensor(rows, device=device))
        tokens, segments, relatives, ends = [], [], [], []
        for q, chunk in group:
            t, sg, rl = [], [], []
            for i, k in enumerate(chunk):
                own = questions[q][1][k]
                t += own
                sg += [i] * len(own)
                rl += list(range(len(own)))
                ends.append((len(tokens), len(t) - 1))
            tokens.append(t)
            segments.append(sg)
            relatives.append(rl)
        width = max(map(len, tokens))
        x = torch.tensor([t + [self.pad_id] * (width - len(t)) for t in tokens], device=device)
        segment = torch.tensor([sg + [-1] * (width - len(sg)) for sg in segments], device=device)
        relative = torch.tensor([rl + [0] * (width - len(rl)) for rl in relatives], device=device)
        position = torch.tensor([[lengths[q]] * width for q in rows], device=device) + relative
        masks = self._masks(pads, lengths, longest, rows, segment, relative)
        h = self.decoder(input_ids=x, attention_mask=masks, position_ids=position, cache=c,
                         use_cache=True).last_hidden_state
        return h[torch.tensor([r for r, _ in ends], device=device), torch.tensor([e for _, e in ends], device=device)]

    def pack_leaves(self, questions: list, grad: bool) -> list:
        """The last state of each candidate's reading, for each of the questions ((shared, own) each) read together
        as one pack (see the module's docstring): one tensor of its candidates' states for each question."""
        device = self.device
        lengths = [len(shared) for shared, _ in questions]
        longest = max(lengths)
        pads = [longest - n for n in lengths]
        x = torch.tensor([[self.pad_id] * p + shared for p, (shared, _) in zip(pads, questions)], device=device)
        m = torch.tensor([[0] * p + [1] * n for p, n in zip(pads, lengths)], device=device)
        position = torch.tensor([[0] * p + list(range(n)) for p, n in zip(pads, lengths)], device=device)
        budget = self.pass_tokens if self.pass_tokens is not None else math.inf
        groups = candidate_passes([owns for _, owns in questions], longest, self.per_pass, budget)
        found = {}
        # Training: each layer is read again in the backward pass, not kept
        with self._layer_checkpoints() if grad else contextlib.nullcontext():
            cache = self.decoder(input_ids=x, attention_mask=m, position_ids=position, use_cache=True).cache
            passes = [self._pass(cache, pads, lengths, longest, questions, group) for group in groups]
        for group, states in zip(groups, passes):
            i = 0
            for q, chunk in group:
                for k in chunk:
                    found[(q, k)] = states[i]
                    i += 1
        return [torch.stack([found[(q, k)] for k in range(len(owns))]) for q, (_, owns) in enumerate(questions)]

    def leaves(self, shared: list, own: list, grad: bool) -> torch.Tensor:
        """The last state of each candidate's reading of one question (a pack of one)."""
        return self.pack_leaves([(shared, own)], grad)[0]

    def pack_outputs(self, questions: list, grad: bool) -> list:
        """The head's (scores, states) of each of the questions ((shared, own) each), read as one pack."""
        device = self.device
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            if grad:
                found = self.pack_leaves(questions, grad=True)
            else:
                with torch.no_grad():
                    found = self.pack_leaves(questions, grad=False)
        return [outputs(self.head, leaves) for leaves in found]

    def pack_losses(self, rows: list, grad: bool) -> list:
        """The loss of each of the encoded rows (see choice_loss), read as one pack."""
        found = self.pack_outputs([(r["shared"], r["own"]) for r in rows], grad)
        return [choice_loss(self.head, z, states, r["target"], r.get("none")) for (z, states), r in zip(found, rows)]

    def outputs(self, shared: list, own: list, grad: bool) -> tuple:
        """The head's (scores, states) of the candidates of one question (see outputs); with grad False, the model
        is read without gradients."""
        device = self.device
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            if grad:
                leaves = self.leaves(shared, own, grad=True)
            else:
                with torch.no_grad():
                    leaves = self.leaves(shared, own, grad=False)
        return outputs(self.head, leaves)

    def scores(self, shared: list, own: list, grad: bool) -> torch.Tensor:
        """The head's scores of the candidates of one question."""
        return self.outputs(shared, own, grad)[0]

    def question_loss(self, shared: list, own: list, target: list, grad: bool,
                      none: Optional[int] = None) -> torch.Tensor:
        """The loss of one question (see choice_loss); with grad False the language model reads without gradients
        and only the head learns. none: the index of the question's none candidate, for a head with a none
        output."""
        z, states = self.outputs(shared, own, grad)
        return choice_loss(self.head, z, states, target, none)


def answer(chooser: Chooser, rows: list, progress: Optional[Callable[[int], None]] = None) -> list:
    """(the top candidate, its probability, every candidate's probability) of each encoded row, the model in
    evaluation mode and without gradients; its mode is put back after. progress is called after each row with the
    number of rows answered and that row's top candidate."""
    training = chooser.training
    chooser.eval()
    found = []
    try:
        with torch.no_grad():
            for row in rows:
                z, states = chooser.outputs(row["shared"], row["own"], grad=False)
                best, probability = choose(chooser.head, z, states, row.get("none"))
                found.append((best, probability, probabilities(chooser.head, z, states, row.get("none"))))
                if progress is not None:
                    progress(len(found), best)
    finally:
        chooser.train(training)
    return found


def copy_trainable(source: Chooser, target: Chooser) -> None:
    """The adapter and the head of source copied into target, by name: target answers as source would on its own
    base weights. Every name must be in both."""
    have, into = source.trainable(), target.trainable()
    if set(have) != set(into):
        raise ValueError(f"the two choosers differ in what trains: {sorted(set(have) ^ set(into))[:4]}")
    with torch.no_grad():
        for name, value in have.items():
            into[name].copy_(value.to(device=into[name].device, dtype=into[name].dtype))


def score(rows: list, found: list) -> dict:
    """{group: {"right": count, "of": rows}}: how many rows' top candidate is a right one, by group ("all" when the
    rows have none)."""
    groups = {}
    for row, (best, *_) in zip(rows, found):
        counts = groups.setdefault(row.get("group") or GROUP, {"right": 0, "of": 0})
        counts["right"] += int(bool(row["right"][best]))
        counts["of"] += 1
    return dict(sorted(groups.items()))


# Saving and loading

def save(chooser: Chooser, folder, config: dict, tokenizer=None) -> None:
    """The adapter (PEFT's save_pretrained), the head (HEAD_FILE) and the config (CONFIG_FILE) into `folder`."""
    from safetensors.torch import save_file

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    parameters = dict(chooser.peft.named_parameters())
    # The adapter by name, whether or not it trains now (it does not during the head-only questions)
    chooser.peft.save_pretrained(str(folder), state_dict={n: parameters[n].detach().cpu()
                                                         for n in chooser.adapter_names})
    save_file({n: p.detach().float().contiguous().cpu() for n, p in chooser.head.named_parameters()},
              str(folder / HEAD_FILE))
    (folder / CONFIG_FILE).write_text(json.dumps(config, indent=1))
    if tokenizer is not None:
        tokenizer.save_pretrained(str(folder))


def load(chooser: Chooser, folder) -> None:
    """The adapter and the head saved in `folder` (see save), copied into `chooser`; refused when they are not its."""
    from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file

    folder = Path(folder)
    parameters = dict(chooser.peft.named_parameters())
    expected = set(get_peft_model_state_dict(chooser.peft, state_dict={n: parameters[n]
                                                                      for n in chooser.adapter_names}))
    adapter = load_file(str(folder / "adapter_model.safetensors"))
    if set(adapter) != expected:
        raise ValueError(f"{folder}: the saved adapter is not this model's: missing "
                         f"{sorted(expected - set(adapter))[:5]}, unknown {sorted(set(adapter) - expected)[:5]}")
    result = set_peft_model_state_dict(chooser.peft, adapter)
    if result.unexpected_keys:
        raise ValueError(f"{folder}: the saved adapter has weights the model has not: {result.unexpected_keys[:5]}")
    head = load_file(str(folder / HEAD_FILE))
    own = dict(chooser.head.named_parameters())
    if set(head) != set(own):
        raise ValueError(f"{folder}: the saved head is not this head: missing {sorted(set(own) - set(head))[:5]}, "
                         f"unknown {sorted(set(head) - set(own))[:5]}")
    with torch.no_grad():
        for name, value in head.items():
            if value.shape != own[name].shape:
                raise ValueError(f"{folder}: the head's {name} is {tuple(value.shape)}, and this head's "
                                 f"{tuple(own[name].shape)}")
            own[name].copy_(value.to(own[name].device, own[name].dtype))


CHECKPOINT_FILES = ("adapter_model.safetensors", HEAD_FILE, "optimizer.pt", "trainer_state.json")


def _read_checkpoint(folder: Path, effective_batch) -> dict:
    """A checkpoint folder of a choice training as a start_from state. Its step (trainer_state.json) times
    `effective_batch` is the questions done; "planned_steps" is the length of the training that saved it. The
    adapter and the head are under the names of their files, and AdamW's state by number, as Transformers saves
    it (optimizer.pt): "checkpoint" holds them until name_checkpoint gives each its parameter's name, which needs
    the model. The milestone records of the training that saved it, up to its step, are listed first."""
    from safetensors.torch import load_file

    missing = [name for name in CHECKPOINT_FILES if not (folder / name).is_file()]
    if missing:
        raise FileNotFoundError(f"start_from: {folder} is not a checkpoint of a choice training: it has no "
                                f"{', '.join(missing)}")
    if effective_batch is None:
        raise ValueError(f"start_from: {folder} is a checkpoint, whose questions done are its steps times the "
                         "training's effective_batch, which was not given")
    state = json.loads((folder / "trainer_state.json").read_text())
    step, planned = state.get("global_step"), state.get("max_steps")
    for name, value in (("global_step", step), ("max_steps", planned)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"start_from: {folder / 'trainer_state.json'} has no whole {name}: {value!r}")
    saved = torch.load(str(folder / "optimizer.pt"), map_location="cpu", weights_only=True)
    if not isinstance(saved, dict) or not isinstance(saved.get("state"), dict) or not isinstance(
            saved.get("param_groups"), list):
        raise ValueError(f"start_from: {folder / 'optimizer.pt'} is not an optimizer's state")
    groups = [list(group["params"]) for group in saved["param_groups"]]
    numbers = [n for group in groups for n in group]
    if numbers != list(range(len(numbers))) or len(groups) != 2:
        raise ValueError(f"start_from: {folder / 'optimizer.pt'} does not number the adapter's parameters, then the "
                         "head's, from 0")
    by_number = []
    for n in numbers:
        entry = saved["state"].get(n)
        if entry is not None and (sorted(entry) != sorted(ADAM_KEYS) or not all(isinstance(v, torch.Tensor)
                                                                               for v in entry.values())):
            raise ValueError(f"start_from: the optimizer state of parameter {n} of {folder / 'optimizer.pt'} must "
                             f"be the tensors {', '.join(ADAM_KEYS)}")
        by_number.append(entry)
    milestones = []
    for record in sorted((folder.parent / "milestones").glob("step-*/milestone.json")):
        found = json.loads(record.read_text())
        if isinstance(found, dict) and isinstance(found.get("step"), int) and found["step"] <= step:
            milestones.append(found)
    milestones.sort(key=lambda m: m["step"])
    return {"examples": step * effective_batch, "planned_steps": planned, "trainable": None, "optimizer": None,
            "checkpoint": {"folder": str(folder), "adapter": load_file(str(folder / CHECKPOINT_FILES[0])),
                           "head": load_file(str(folder / HEAD_FILE)), "optimizer": by_number,
                           "adapter_parameters": len(groups[0])},
            "milestones": milestones}


def name_checkpoint(chooser: Chooser, start: dict) -> None:
    """A checkpoint's start state (_read_checkpoint) by the names of the chooser's parameters, in place: each
    adapter tensor by the parameter PEFT saves under its file name, the head's as head.<path>, and AdamW's state
    of parameter number n as the n-th trainable parameter's, the adapter's in named_parameters() order, then the
    head's, which is the order the training's optimizer takes them in. A state already by name is left as it is."""
    held = start.get("checkpoint")
    if held is None:
        return
    from peft.utils import get_peft_model_state_dict

    folder = held["folder"]
    parameters = dict(chooser.peft.named_parameters())
    # PEFT's file names of the adapter's parameters, in their order: a name without its adapter's
    keys = list(get_peft_model_state_dict(chooser.peft, state_dict={n: parameters[n] for n in chooser.adapter_names}))
    adapters = list(chooser.peft.peft_config)
    if len(keys) != len(chooser.adapter_names) or not all(
            any(name.replace(f".{a}", "") == key for a in adapters) for name, key in zip(chooser.adapter_names, keys)):
        raise ValueError(f"start_from: PEFT does not save this model's {len(chooser.adapter_names)} adapter "
                         f"parameters each under its name without the adapter's ({len(keys)} file names)")
    missing, unknown = set(keys) - set(held["adapter"]), set(held["adapter"]) - set(keys)
    if missing or unknown:
        raise ValueError(f"start_from: the adapter of {folder} is not this model's: "
                         + "; ".join(part for part in (f"not in the folder: {_names(missing)}" if missing else "",
                                                       f"not trained here: {_names(unknown)}" if unknown else "")
                                     if part))
    trainable = {name: held["adapter"][key] for name, key in zip(chooser.adapter_names, keys)}
    trainable.update({HEAD_PREFIX + n: value for n, value in held["head"].items()})
    names = list(chooser.trainable())
    if held["adapter_parameters"] != len(chooser.adapter_names) or len(held["optimizer"]) != len(names):
        raise ValueError(f"start_from: the optimizer of {folder} holds {held['adapter_parameters']} adapter "
                         f"parameters of {len(held['optimizer'])} in all, and this model trains "
                         f"{len(chooser.adapter_names)} of {len(names)}")
    start["trainable"] = trainable
    start["optimizer"] = {name: entry for name, entry in zip(names, held["optimizer"]) if entry is not None}
    del start["checkpoint"]


def read_start(path, effective_batch=None) -> dict:
    """A start_from state, checked for its form. A file: {"examples": N, "trainable": {name: tensor}, "optimizer":
    {name: {"step", "exp_avg", "exp_avg_sq"}}, "milestones": [...] optional}. A folder: a checkpoint of a choice
    training (_read_checkpoint), whose questions done are its steps times `effective_batch`."""
    path = Path(path)
    if path.is_dir():
        return _read_checkpoint(path, effective_batch)
    if not path.is_file():
        raise FileNotFoundError(f"start_from: no file or checkpoint folder {path}")
    state = torch.load(str(path), map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise ValueError(f"start_from: {path} holds {type(state).__name__}, not a mapping")
    missing = [k for k in START_KEYS if k not in state]
    unknown = sorted(set(state) - set(START_KEYS) - {"milestones"})
    if missing or unknown:
        raise ValueError(f"start_from: {path} must hold {', '.join(START_KEYS)} and optionally milestones; "
                         f"missing {missing}, unknown {unknown}")
    examples = state["examples"]
    if isinstance(examples, torch.Tensor) and examples.numel() == 1 and not examples.is_floating_point():
        examples = int(examples)
    if isinstance(examples, bool) or not isinstance(examples, int) or examples < 0:
        raise ValueError(f"start_from: examples must be a whole number of questions, not {examples!r}")
    trainable = state["trainable"]
    if not isinstance(trainable, dict) or not all(isinstance(k, str) and isinstance(v, torch.Tensor)
                                                  for k, v in trainable.items()):
        raise ValueError("start_from: trainable must map parameter names to tensors")
    optimizer = state["optimizer"]
    if not isinstance(optimizer, dict):
        raise ValueError("start_from: optimizer must map parameter names to AdamW's state")
    for name, entry in optimizer.items():
        if not isinstance(entry, dict) or sorted(entry) != sorted(ADAM_KEYS) or not all(
                isinstance(v, torch.Tensor) for v in entry.values()):
            raise ValueError(f"start_from: the optimizer state of {name!r} must be the tensors {', '.join(ADAM_KEYS)}")
    milestones = state.get("milestones")
    if milestones is not None and (not isinstance(milestones, list) or not all(isinstance(m, dict)
                                                                               for m in milestones)):
        raise ValueError("start_from: milestones must be a list of records")
    return {"examples": examples, "trainable": trainable, "optimizer": optimizer, "milestones": milestones or []}


def _names(names) -> str:
    names = sorted(names)
    return ", ".join(names[:5]) + (f" and {len(names) - 5} more" if len(names) > 5 else "")


def check_start(chooser: Chooser, start: dict) -> None:
    """Refuse a start_from state that does not name exactly the chooser's trainable parameters, in their shapes.
    A checkpoint's state gets its names here first (name_checkpoint)."""
    name_checkpoint(chooser, start)
    trainable = chooser.trainable()
    missing, unknown = set(trainable) - set(start["trainable"]), set(start["trainable"]) - set(trainable)
    if missing or unknown:
        raise ValueError("start_from: the saved parameters are not this model's trainable ones: "
                         + "; ".join(part for part in (f"not in the file: {_names(missing)}" if missing else "",
                                                       f"not trainable here: {_names(unknown)}" if unknown else "")
                                     if part))
    for name, value in start["trainable"].items():
        if value.shape != trainable[name].shape:
            raise ValueError(f"start_from: {name} is {tuple(value.shape)} in the file, and "
                             f"{tuple(trainable[name].shape)} here")
    unknown = set(start["optimizer"]) - set(trainable)
    if unknown:
        raise ValueError(f"start_from: optimizer state of parameters that are not trainable here: {_names(unknown)}")
    for name, entry in start["optimizer"].items():
        for key in ("exp_avg", "exp_avg_sq"):
            if entry[key].shape != trainable[name].shape:
                raise ValueError(f"start_from: the optimizer's {key} of {name} is {tuple(entry[key].shape)}, and the "
                                 f"parameter {tuple(trainable[name].shape)}")


def apply_start(chooser: Chooser, start: dict, optimizer=None) -> None:
    """The start_from tensors copied into the chooser's parameters; with `optimizer` (AdamW over them), its state
    set by name."""
    name_checkpoint(chooser, start)
    trainable = chooser.trainable()
    with torch.no_grad():
        for name, value in start["trainable"].items():
            trainable[name].copy_(value.to(trainable[name].device, trainable[name].dtype))
    if optimizer is not None:
        for name, entry in start["optimizer"].items():
            p = trainable[name]
            optimizer.state[p] = {"step": entry["step"].to(torch.float32).cpu(),
                                  "exp_avg": entry["exp_avg"].to(p.device, p.dtype),
                                  "exp_avg_sq": entry["exp_avg_sq"].to(p.device, p.dtype)}


# Preprocessing: the rows encoded once, into a folder keyed by what made them (see meepsquared._preprocess)

def _identity(data) -> object:
    from meepsquared import _preprocess

    if isinstance(data, (list, tuple)):
        return [_identity(d) for d in data]
    return _preprocess.data_identity(data, None, None)


def inputs(job, tokenizer) -> dict:
    """Every input a choice preprocessing depends on (the data files' bytes, the tokenizer as loaded, the versions)."""
    from meepsquared import _preprocess

    for where, data in (("data", job.data), ("eval_data", job.eval_data)):
        for item in (data if isinstance(data, (list, tuple)) else [data] if data is not None else []):
            if not isinstance(item, (str, os.PathLike)) or not Path(item).is_file():
                raise FileNotFoundError(f"{where}: no file {item}")
    found = {"key_version": _preprocess.KEY_VERSION, "task": "choice", "format": FORMAT, "data": _identity(job.data),
             "eval_data": _identity(job.eval_data) if job.eval_data is not None else None,
             "tokenizer": _preprocess.tokenizer_identity(tokenizer), "versions": _preprocess.versions()}
    # Named only when given, so that the folders of jobs without it keep their keys
    if job.recipe.train_group_column is not None:
        found["train_group_column"] = job.recipe.train_group_column
    return found


def _facts(rows: list) -> dict:
    counts = [len(r["own"]) for r in rows]
    sizes = [tokens_read(r) for r in rows]
    return {"candidates": {"least": min(counts), "median": statistics.median(counts), "most": max(counts)},
            "tokens_read": {"least": min(sizes), "median": statistics.median(sizes), "most": max(sizes)}}


def _write(rows: list, path: Path) -> None:
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def preprocess(job, cache_dir, say=print):
    """The job's rows checked and encoded into `<cache_dir>/<key>`, found there when made before from the same
    inputs. Returns meepsquared._preprocess's Outcome."""
    import shutil

    from meepsquared import _preprocess
    from meepsquared.models import load_tokenizer

    if job.task != "choice":
        raise ValueError(f"this preprocessing is for task 'choice', and the job's task is {job.task!r}")
    tokenizer = job.tokenizer if job.tokenizer is not None else load_tokenizer(job.model)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    key_inputs = inputs(job, tokenizer)
    key = _preprocess.key_of(key_inputs)
    target = cache_dir / key
    if _preprocess.found(target, key_inputs):
        report = _preprocess.report_of(target)
        say(f"preprocessed data found in {target}: {report['decision']['text']}")
        return _preprocess.Outcome(str(target), key, True, report)
    rows, source = read_encoded(job.data, tokenizer, "data", target=True, right=False,
                                group_column=job.recipe.train_group_column)
    eval_rows = eval_source = None
    if job.eval_data is not None:
        eval_rows, eval_source = read_encoded(job.eval_data, tokenizer, "eval_data", target=True, right=False)
    facts = _facts(rows)
    text = (f"{len(rows):,} questions of {facts['candidates']['least']} to {facts['candidates']['most']} candidates, "
            f"{facts['tokens_read']['least']:,} to {facts['tokens_read']['most']:,} tokens read per question")
    value = {"rows": len(rows), "eval_rows": len(eval_rows) if eval_rows else None, **facts}
    reason = ("every row has a prompt, 2 or more candidates and a target that sums to 1; the rows are kept in the "
              "file's order, which is the order they train in")
    report = {"decision": {"name": "data_checks", "label": "data checks", "value": value, "text": text,
                           "reason": reason},
              "kind": "choice questions", "rows": len(rows), "eval_rows": value["eval_rows"],
              "source": source, "eval_source": eval_source, **facts}
    building = cache_dir / f".building-{os.getpid()}"
    shutil.rmtree(building, ignore_errors=True)
    building.mkdir()
    try:
        _write(rows, building / TRAIN_FILE)
        if eval_rows is not None:
            _write(eval_rows, building / EVAL_FILE)
        (building / _preprocess.REPORT_FILE).write_text(json.dumps(report, indent=2))
        (building / _preprocess.KEY_FILE).write_text(json.dumps(key_inputs, indent=2, sort_keys=True))
        try:
            building.rename(target)
        except OSError:
            if not _preprocess.found(target, key_inputs):
                raise
            return _preprocess.Outcome(str(target), key, True, report)
    finally:
        shutil.rmtree(building, ignore_errors=True)
    say(f"preprocessed data built in {target}: {text}")
    return _preprocess.Outcome(str(target), key, False, report)


def open_folder(folder, key_inputs: dict) -> tuple:
    """(rows, eval rows or None, report) of a choice preprocessing folder whose key is `key_inputs`; refused
    otherwise."""
    from meepsquared import _preprocess

    folder = Path(folder)
    key_file = folder / _preprocess.KEY_FILE
    if not key_file.is_file() or not (folder / TRAIN_FILE).is_file():
        raise ValueError(f"preprocessed: {folder} is not a choice preprocessing folder (no {_preprocess.KEY_FILE} and "
                         f"{TRAIN_FILE})")
    kept = json.loads(key_file.read_text())
    if kept != key_inputs:
        raise ValueError(f"preprocessed: {folder} was made from other inputs than this job's: "
                         f"{', '.join(_preprocess.differences(kept, key_inputs))} differ; preprocess the job again")
    report = _preprocess.report_of(folder)

    def read(name: str) -> list:
        return [json.loads(line) for line in (folder / name).read_text().splitlines() if line]

    return read(TRAIN_FILE), read(EVAL_FILE) if (folder / EVAL_FILE).is_file() else None, report
