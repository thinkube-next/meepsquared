# Copyright Alejandro Martínez Corriá and the Thinkube contributors
# SPDX-License-Identifier: Apache-2.0

# Run by test_ddp.py under torchrun with 2 CPU processes: a TrainingJob of four steps over two epochs.
# With TASK=dpo, kto or orpo it trains pairs of answers, with METHOD=full every weight, held in bfloat16.
# Each process records the batches it trains, and prints whether they are its share of the micro-batches
# meepsquared laid out, as Accelerate gives them.
import json
import os
from pathlib import Path

import torch
from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

import meepsquared as m2
from meepsquared import _batches

words = ["<unk>", "<pad>", "</s>", "the", "hare", "runs", "fast", "and", "sloth", "sleeps"]
backend = Tokenizer(WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
backend.pre_tokenizer = Whitespace()
tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>", pad_token="<pad>", eos_token="</s>")
torch.manual_seed(0)
model = LlamaForCausalLM(LlamaConfig(vocab_size=len(words), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                     num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64))
model._meepsquared = {"padding_free": True, "liger": False}
method = os.environ.get("METHOD", "lora")
if method == "full":
    model.to(torch.bfloat16)
data = Dataset.from_dict({"text": ["the hare runs fast", "and the sloth sleeps", "the sloth runs", "the hare sleeps",
                                   "the hare", "the sloth runs fast"]})
task = os.environ.get("TASK", "sft")
if task != "sft":
    data = Dataset.from_dict({"prompt": ["the hare", "the sloth", "and the hare", "and the sloth", "the fast hare",
                                         "the fast sloth"],
                              "chosen": [" runs", " sleeps", " runs fast", " sleeps", " runs", " runs fast"],
                              "rejected": [" sleeps fast", " runs", " sleeps", " runs fast", " sleeps", " runs"]})
# 4 examples per update, 2 on each process, one per micro-batch: 3 micro-batches an epoch on each
# process, 2 updates an epoch; 4 steps take two epochs. KTO trains the 6 pairs as 12 answers, 2 per micro-batch
micro = 2 if task == "kto" else 1
job = m2.TrainingJob(model=model, tokenizer=tokenizer, data=data, task=task, method=method, steps=4,
                     output=os.environ["OUT"], preprocessed=os.environ.get("PREPROCESSED"),
                     recipe=m2.Recipe(effective_batch=4 * micro, optimizer="adamw_torch"),
                     overrides=m2.Overrides(micro_batch=micro, checkpointed_layers=0))
if os.environ.get("PREPROCESS_ONLY"):
    # Run alone, before the launch: the data preprocessed, its folder printed
    print(job.preprocess(os.environ["PREPROCESS_ONLY"]).folder)
    raise SystemExit(0)
trainer = job.trainer()
seen = []
ids = "chosen_input_ids" if task == "orpo" else "input_ids"
step = trainer.training_step


def recording(model, inputs, *args, **kwargs):
    seen.append(inputs[ids].tolist())
    return step(model, inputs, *args, **kwargs)


trainer.training_step = recording
result = job.train()
laid = trainer._meepsquared_layout
rank = int(os.environ["RANK"])
shares = [_batches.share(batches, laid.batch_size, laid.loading.drop_last, laid.loading, rank)[1]
          for batches in laid.epochs]
mine, steps = _batches.trained_by(shares, laid.per_epoch, 2, 4)
expected = [trainer.data_collator([trainer.train_dataset[i] for i in batch])[ids].tolist() for batch in mine]
# A file per process: the processes' printed lines can interleave
Path(os.environ["OUT"], f"result-{rank}.json").write_text(json.dumps(
    {"rank": rank, "same": seen == expected, "batches": len(seen), "steps": result.steps, "planned": steps,
     "epochs": len(laid.epochs), "processes": laid.loading.processes,
     "adapter": sum(float(p.detach().double().abs().sum()) for p in trainer.model.parameters() if p.requires_grad)}))
