# Copyright Alejandro Martínez Corriá and the Thinkube contributors
# SPDX-License-Identifier: Apache-2.0

"""A trained choice model, loaded to answer and score questions.

    import meepsquared as m2
    chooser = m2.MeepChooser.from_pretrained("out/choice")
    chooser.answer([{"prompt": "...", "candidates": ["bug", "feature", "question"]}])
    # [{"chosen": 0, "probability": 0.93, "probabilities": [0.93, 0.05, 0.02]}]
    chooser.score("test.jsonl", "out/scored")   # answers.jsonl and scores.json in out/scored

The folder is what a TrainingJob(task="choice") saved: the adapter
(adapter_config.json, adapter_model.safetensors), the head, choice.json and
the tokenizer; or one of its milestones' folders. The base model is the one
choice.json names, loaded again as the training loaded it, or the one given.
"""

import json
from pathlib import Path
from typing import Optional

from meepsquared import _choice

SCORES = "scores.json"


class MeepChooser:
    """A choice model on its base, with its tokenizer: answer() picks a candidate of each question, score() counts
    the questions whose pick is a right one."""

    def __init__(self, chooser, tokenizer, config: dict):
        self.chooser, self.tokenizer, self.config = chooser, tokenizer, config

    @classmethod
    def from_pretrained(cls, path, model=None, tokenizer=None, attention: Optional[str] = None) -> "MeepChooser":
        """The choice model saved in `path`, on the base its training named (choice.json's "model"), or on `model`:
        a path of the same model, or a model loaded by MeepLanguageModel.from_pretrained for the method the training
        used. The tokenizer saved in `path`, or the one given. attention: the attention implementation, sdpa as the
        training's."""
        import torch
        from transformers import AutoTokenizer

        from meepsquared._choice_job import ATTENTION, QLORA_DOUBLE_QUANT, QLORA_DTYPE
        from meepsquared.models import MeepLanguageModel

        folder = Path(path)
        for name in (_choice.CONFIG_FILE, "adapter_config.json", "adapter_model.safetensors", _choice.HEAD_FILE):
            if not (folder / name).is_file():
                raise FileNotFoundError(f"{folder} has no {name}: it is not a folder a choice training saved")
        config = json.loads((folder / _choice.CONFIG_FILE).read_text())
        adapter = json.loads((folder / "adapter_config.json").read_text())
        method = config["method"]
        if model is None or isinstance(model, (str, Path)):
            name = str(model) if model is not None else config["model"]
            four_bit = {"dtype": QLORA_DTYPE, "double_quant": QLORA_DOUBLE_QUANT} if method == "qlora" else {}
            model, loaded_tokenizer = MeepLanguageModel.from_pretrained(
                name, load_in_4bit=method == "qlora", load_in_fp8=method == "fp8", load_in_nvfp4=method == "nvfp4",
                liger=False, attn_implementation=attention or ATTENTION, **four_bit)
        elif getattr(model, "_meepsquared", None) is None:
            raise TypeError("model: a loaded model must come from MeepLanguageModel.from_pretrained")
        if tokenizer is None:
            tokenizer = AutoTokenizer.from_pretrained(str(folder))
        for p in model.parameters():
            p.requires_grad_(False)
        # The adapter's modules by the full names the training gave them; load() refuses an adapter that is not
        # this model's
        peft = MeepLanguageModel.get_peft_model(model, r=adapter["r"], lora_alpha=adapter["lora_alpha"],
                                                lora_dropout=0.0, target_modules=list(adapter["target_modules"]),
                                                use_gradient_checkpointing=False, fused_lora=False,
                                                compile_layers=False)
        decoder = peft.get_base_model().get_decoder()
        head = _choice.build_head(decoder.config.hidden_size, config["head"], config["set_layers"],
                                  config["none_output"]).to(next(decoder.parameters()).device)
        chooser = _choice.Chooser(peft, decoder, head, config["head"], config["candidates_per_pass"],
                                  tokenizer.pad_token_id)
        _choice.load(chooser, folder)
        for p in chooser.parameters():
            p.requires_grad_(False)
        return cls(chooser.eval(), tokenizer, config)

    def _encoded(self, data, right: bool) -> list:
        encoded, _ = _choice.read_encoded(data, self.tokenizer, "data", target=False, right=right,
                                          none=self.config["none_output"])
        return encoded

    def answer(self, data) -> list:
        """Each question's top candidate (its index), its probability, and every candidate's probability. data: rows
        ({"prompt", "candidates"}, and "none" for a head with a none output), or a .jsonl or .parquet file of them."""
        return [{"chosen": best, "probability": probability, "probabilities": list(each)}
                for best, probability, each in _choice.answer(self.chooser, self._encoded(data, right=False))]

    def score(self, data, output=None, progress=None) -> dict:
        """{group: {"right", "of"}}: how many questions' top candidate is a right one, by the rows' "group" ("all"
        when they have none). Each row needs "right". With output, a folder: each row's answer in answers.jsonl
        ({"group", "chosen", "probability", "right", "probabilities"}, as a milestone's) and the counts in
        scores.json. progress is called after each row with the number answered."""
        rows = self._encoded(data, right=True)
        found = _choice.answer(self.chooser, rows, None if progress is None else lambda done, _: progress(done))
        scores = _choice.score(rows, found)
        if output is not None:
            folder = Path(output)
            folder.mkdir(parents=True, exist_ok=True)
            with (folder / _choice.ANSWERS).open("w") as f:
                for row, (best, probability, each) in zip(rows, found):
                    f.write(json.dumps({"group": row.get("group") or _choice.GROUP, "chosen": best,
                                        "probability": round(probability, 6), "right": bool(row["right"][best]),
                                        "probabilities": [round(x, 6) for x in each]}) + "\n")
            (folder / SCORES).write_text(json.dumps(scores, indent=1))
        return scores
