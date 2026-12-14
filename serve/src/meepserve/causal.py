# Copyright Alejandro Martínez Corriá and the Thinkube contributors
# SPDX-License-Identifier: Apache-2.0

"""The causal engine: a causal language model base with Transformers, and LoRA adapters switched by name.

The base is loaded as a choice training of Meep² loads it, so that an adapter
trained on its weights reads the same weights here:

- weights "nf4" (Meep²'s method qlora): 4-bit NF4 without double
  quantization, computing in bfloat16, with bitsandbytes;
- weights "bf16" (Meep²'s method lora): bfloat16.

Attention is PyTorch's SDPA, as the choice training reads its candidates
after the shared cache with a mask; a choice part reads them through
candidate_states. The adapters are LoRA (PEFT) on the language model's
linear layers named by the part, outside the vision, audio and image
modules; each part's adapter is kept under a name the engine gives, so
several parts share one copy of the base.
"""

import contextlib
import copy
from typing import Optional

import torch
from torch import nn

from meepserve import PartError

WEIGHTS = ("nf4", "bf16")
# The tokens a pass of candidates holds when a part gives no candidates per pass: its candidates, right-padded to
# the longest of them, as many together as fit (Meep²'s choice training reads them so, with the same default)
PASS_TOKENS = 16384
# The candidate tokens in one row of a candidate pass, at most (a candidate longer than this is a row alone). A
# candidate attends only to the shared text and itself, but attention is computed between all the tokens of a row,
# so its cost grows with the square of the row: short rows compute less of what the mask discards
ROW_TOKENS = 512
# The modules of a multimodal base a choice adapter leaves out (their names contain one of these)
TOWERS = ("vision", "audio", "image")


class CausalBase:
    """A causal language model base and its tokenizer, on `device` (the first GPU when there is one)."""

    name = "causal"

    def __init__(self, path, weights: str, device: Optional[str] = None):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if weights not in WEIGHTS:
            raise PartError(f"the causal engine holds a base with weights {list(WEIGHTS)}, not {weights!r}")
        self.device = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.weights = weights
        if weights == "nf4":
            if self.device.type != "cuda":
                raise PartError("weights nf4 are bitsandbytes' 4-bit weights, which run on a CUDA GPU")
            from transformers import BitsAndBytesConfig

            quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                              bnb_4bit_compute_dtype=torch.bfloat16,
                                              bnb_4bit_use_double_quant=False)
            index = self.device.index if self.device.index is not None else torch.cuda.current_device()
            self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="sdpa",
                                                              quantization_config=quantization,
                                                              device_map={"": index})
        else:
            self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16,
                                                              attn_implementation="sdpa").to(self.device)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model.eval()
        self.tokenizer = AutoTokenizer.from_pretrained(path, legacy=False)
        if self.tokenizer.pad_token_id is None:
            raise PartError(f"the tokenizer of {path} has no pad token, which pads the candidates read together")
        self.peft = None
        self._made = 0

    @property
    def hidden(self) -> int:
        return self.decoder().config.hidden_size

    def decoder(self):
        """The text model inside the base (and inside its adapters, when it has some)."""
        model = self.peft.get_base_model() if self.peft is not None else self.model
        return model.get_decoder()

    def targets(self, names: list) -> list:
        """The full names of the linear layers `names` names, outside the vision, audio and image modules. As in
        PEFT's target_modules, a name is a layer's whole name or the end of it after a dot: k_proj names every
        k_proj layer, model.language_model.layers.1.self_attn.k_proj names one. A layer that holds adapters already
        is named as it was before PEFT wrapped it (its linear layer is then its base_layer)."""
        found = []
        for n, m in self.model.named_modules():
            if not isinstance(m, nn.Linear):
                continue
            n = n.removesuffix(".base_layer")
            if any(n == k or n.endswith("." + k) for k in names) and not any(tower in n for tower in TOWERS):
                found.append(n)
        return found

    def add_lora(self, folder, rank: int, alpha, names: list, state: dict) -> str:
        """A LoRA adapter of `rank` and `alpha` on the layers `names` (see targets), its weights `state` as PEFT
        saves them; every name of the state must be the adapter's and every one of the adapter's in the state.
        Returns the adapter's name in the engine."""
        from peft import LoraConfig, get_peft_model
        from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict

        targets = self.targets(names)
        if not targets:
            raise PartError(f"no linear layer of the base's language model is named one of {names}")
        config = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.0, bias="none", target_modules=targets,
                            task_type="CAUSAL_LM")
        self._made += 1
        name = f"part-{self._made}"
        if self.peft is None:
            self.peft = get_peft_model(self.model, config, adapter_name=name)
        else:
            self.peft.add_adapter(name, config)
        expected = set(get_peft_model_state_dict(self.peft, adapter_name=name))
        if set(state) != expected:
            missing, unknown = sorted(expected - set(state)), sorted(set(state) - expected)
            self.remove_lora(name)
            raise PartError(f"the adapter does not fit the base: missing {missing[:4]}, unknown {unknown[:4]}")
        result = set_peft_model_state_dict(self.peft, state, adapter_name=name)
        if result.unexpected_keys:
            self.remove_lora(name)
            raise PartError(f"the adapter has weights the base has not: {result.unexpected_keys[:4]}")
        for p in self.peft.parameters():
            p.requires_grad_(False)
        self.peft.eval()
        return name

    def remove_lora(self, name: str) -> None:
        """The adapter `name` removed from the base; the last one removed leaves the base as it was loaded."""
        if self.peft is None or name not in self.peft.peft_config:
            raise PartError(f"the engine holds no adapter named {name}")
        if len(self.peft.peft_config) == 1:
            self.model = self.peft.unload()
            self.peft = None
        else:
            self.peft.delete_adapter(name)

    def names(self) -> list:
        """The names of the adapters the engine holds."""
        return list(self.peft.peft_config) if self.peft is not None else []

    def _suffix(self, decoder, cache, prefix_len: int, own: list) -> torch.Tensor:
        c = copy.copy(cache)
        c.layers = [copy.copy(layer) for layer in cache.layers]
        c.batch_repeat_interleave(len(own))
        width = max(map(len, own))
        pad = self.tokenizer.pad_token_id
        x = torch.tensor([o + [pad] * (width - len(o)) for o in own], device=self.device)
        m = torch.tensor([[1] * (prefix_len + len(o)) + [0] * (width - len(o)) for o in own], device=self.device)
        h = decoder(input_ids=x, attention_mask=m, past_key_values=c, use_cache=True).last_hidden_state
        return h[torch.arange(len(own), device=self.device), torch.tensor([len(o) - 1 for o in own],
                                                                           device=self.device)]

    def candidate_states(self, adapter: Optional[str], shared: list, own: list,
                         per_pass: Optional[int]) -> torch.Tensor:
        """The last state of each candidate's reading with `adapter`: the shared tokens read once with the cache on,
        the cache copied for each group of candidates, read after it right-padded. A group is per_pass candidates,
        or with per_pass None as many as fit in PASS_TOKENS once padded to the longest (one at least)."""
        with self.reading(adapter) as decoder:
            out = decoder(input_ids=torch.tensor([shared], device=self.device), use_cache=True)
            cache = out.past_key_values
            return torch.cat([self._suffix(decoder, cache, len(shared), group) for group in groups(own, per_pass)])

    def many_candidate_states(self, adapter: Optional[str], questions: list, per_pass: Optional[int]) -> list:
        """candidate_states of many questions ((shared, own) each), read in packs as Meep²'s choice training reads
        them (meepsquared._choice.pack_leaves): the shared texts of a pack's questions left-padded and read in one
        pass with the cache on, then the candidates of several questions in each pass, a question's candidates one
        after another in its row of the cache, each seeing only the shared text and itself. A pack and a pass hold
        at most PASS_TOKENS padded tokens; a question's candidates are in rows of at most ROW_TOKENS tokens and
        per_pass candidates, each row after a copy of the question's row of the cache. One tensor per question, its
        candidates' states in their order."""
        found = [None] * len(questions)
        with self.reading(adapter) as decoder:
            for pack in packs([shared for shared, _ in questions], PASS_TOKENS):
                states = self._pack(decoder, [questions[i] for i in pack], per_pass)
                for i, read in zip(pack, states):
                    found[i] = read
        return found

    def _pack(self, decoder, questions: list, per_pass: Optional[int]) -> list:
        device = self.device
        pad_id = self.tokenizer.pad_token_id
        lengths = [len(shared) for shared, _ in questions]
        longest = max(lengths)
        pads = [longest - n for n in lengths]
        x = torch.tensor([[pad_id] * p + shared for p, (shared, _) in zip(pads, questions)], device=device)
        m = torch.tensor([[0] * p + [1] * n for p, n in zip(pads, lengths)], device=device)
        position = torch.tensor([[0] * p + list(range(n)) for p, n in zip(pads, lengths)], device=device)
        cache = decoder(input_ids=x, attention_mask=m, position_ids=position, use_cache=True).past_key_values
        found = {}
        for group in candidate_passes([own for _, own in questions], longest, per_pass, PASS_TOKENS, ROW_TOKENS):
            states = self._pass(decoder, cache, pads, lengths, longest, questions, group)
            i = 0
            for q, chunk in group:
                for k in chunk:
                    found[(q, k)] = states[i]
                    i += 1
        return [torch.stack([found[(q, k)] for k in range(len(own))]) for q, (_, own) in enumerate(questions)]

    def _pass(self, decoder, cache, pads: list, lengths: list, longest: int, questions: list,
              group: list) -> torch.Tensor:
        """The last states of the candidates of `group` ((question, candidates' indices) each), each question's
        candidates read one after another after its row of the shared cache, in the group's order."""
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
        pad_id = self.tokenizer.pad_token_id
        x = torch.tensor([t + [pad_id] * (width - len(t)) for t in tokens], device=device)
        segment = torch.tensor([sg + [-1] * (width - len(sg)) for sg in segments], device=device)
        relative = torch.tensor([rl + [0] * (width - len(rl)) for rl in relatives], device=device)
        position = torch.tensor([[lengths[q]] * width for q in rows], device=device) + relative
        masks = pass_masks(decoder.config, pads, lengths, longest, rows, segment, relative)
        h = decoder(input_ids=x, attention_mask=masks, position_ids=position, past_key_values=c,
                    use_cache=True).last_hidden_state
        return h[torch.tensor([r for r, _ in ends], device=device), torch.tensor([e for _, e in ends], device=device)]

    @contextlib.contextmanager
    def reading(self, name: Optional[str]):
        """While inside: the adapter `name` active (None: the base alone, every adapter off), no gradients, and
        bfloat16 autocast on a GPU; gives the decoder."""
        autocast = torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda")
        if name is None:
            off = self.peft.disable_adapter() if self.peft is not None else contextlib.nullcontext()
            with off, torch.no_grad(), autocast:
                yield self.decoder()
            return
        if self.peft is None or name not in self.peft.peft_config:
            raise PartError(f"the engine holds no adapter named {name}")
        self.peft.set_adapter(name)
        for p in self.peft.parameters():
            p.requires_grad_(False)
        with torch.no_grad(), autocast:
            yield self.decoder()


def groups(own: list, per_pass: Optional[int]) -> list:
    """The candidates' token lists in the order given, cut into the groups read together: per_pass at a time, or
    with per_pass None as many as fit in PASS_TOKENS once right-padded to the longest of the group."""
    if per_pass is not None:
        return [own[s:s + per_pass] for s in range(0, len(own), per_pass)]
    found, group, width = [], [], 0
    for tokens in own:
        wider = max(width, len(tokens))
        if group and wider * (len(group) + 1) > PASS_TOKENS:
            found.append(group)
            group, wider = [], len(tokens)
        group.append(tokens)
        width = wider
    if group:
        found.append(group)
    return found


def packs(shared: list, pass_tokens: int) -> list:
    """The questions, by their shared texts' tokens, in packs read together, as lists of their indices: taken in
    order of their shared texts' length, longest first, each pack as many as fit in pass_tokens once left-padded to
    its longest; a question longer than pass_tokens is a pack alone (meepsquared._choice.packs)."""
    order = sorted(range(len(shared)), key=lambda i: -len(shared[i]))
    found = []
    for i in order:
        if found and (len(found[-1]) + 1) * len(shared[found[-1][0]]) <= pass_tokens:
            found[-1].append(i)
        else:
            found.append([i])
    return found


def candidate_passes(owns: list, longest: int, per_pass: Optional[int], pass_tokens: int, row_tokens: int) -> list:
    """The candidates of a pack's questions in passes. owns: each question's candidates' own tokens; longest: the
    pack's longest shared text. A question's candidates are cut, in their order, into rows of at most row_tokens
    tokens and per_pass candidates (None: no limit); a candidate longer than row_tokens is a row alone. A pass is a
    list of rows, (question, its candidates' indices) each; it holds len(pass) x (longest + its longest row's
    tokens) tokens, at most pass_tokens (a row that does not fit with any other is a pass alone). The rows are
    taken longest first, so that those of a pass are of like length and little of it is padding; a question's rows
    may be in several passes. Meep²'s choice training (meepsquared._choice.candidate_passes) reads a question's
    candidates in one row; the states are the same, as each candidate sees only the shared text and itself."""
    rows = []
    for q, question in enumerate(owns):
        chunk, tokens = [], 0
        for c, own in enumerate(question):
            if chunk and ((per_pass is not None and len(chunk) >= per_pass)
                          or tokens + len(own) > min(row_tokens, pass_tokens - longest)):
                rows.append((q, chunk, tokens))
                chunk, tokens = [], 0
            chunk.append(c)
            tokens += len(own)
        rows.append((q, chunk, tokens))
    rows.sort(key=lambda row: -row[2])
    found, current, width = [], [], 0
    for q, chunk, tokens in rows:
        if current and (len(current) + 1) * (longest + width) <= pass_tokens:
            current.append((q, chunk))
        else:
            if current:
                found.append(current)
            current, width = [(q, chunk)], tokens
    found.append(current)
    return found


def pass_masks(config, pads: list, lengths: list, longest: int, rows: list, segment, relative):
    """The attention masks of a candidate pass, True where a query may attend (meepsquared's ChoiceModel._masks): the
    query's row of the shared cache, and the tokens of its own candidate up to itself; by layer type when the decoder
    has several (full and sliding attention), else one. rows: the pass's questions; segment and relative: each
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
    kinds = getattr(config, "layer_types", None)
    if not kinds:
        return full
    masks = {}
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
            raise PartError(f"the decoder has layers of the kind {kind!r}, which a choice reading does not mask: it "
                            "masks full_attention and sliding_attention")
    return masks
