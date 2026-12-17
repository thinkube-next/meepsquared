# Copyright Alejandro Martínez Corriá and the Thinkube contributors
# SPDX-License-Identifier: Apache-2.0

"""TrainingJob(task="choice"): candidates after one shared text, scored against a target distribution (see
meepsquared._choice).

The plan reads the rows as preprocessed (encoded once, in a folder keyed by
what made it), loads the model as an SFT job does, with "lora", "qlora", "fp8" or "nvfp4",
puts LoRA on the attention projections of the language model (its towers
left out) and builds the head. Then it times updates of the data (see
time_updates), which also measures the peak memory a job should ask for, and
prices every planned update from them.

Training runs Transformers' Trainer, effective_batch questions per optimizer
step, the rows in the order of the data. Each GPU's questions of an update
are read in packs, several questions per forward pass (see
meepsquared._choice), at most pass_tokens padded tokens a pass. AdamW
updates the adapter at learning_rate and the head at
head_learning_rate; the schedule "ramped_linear" multiplies both at
optimizer step s (from 0) by min(1, (s + 1) / warmup_steps) * (1 - s / total
steps). For the first head_only questions of the data the adapter is frozen
and the language model reads without gradients; the head learns. The loss of
a step is the sum of its questions' losses, each divided by effective_batch.

With gpus=N the training is a launch of N processes (torchrun), each on its
own GPU with its own copy of the model, the adapter and the head, made equal
at the start. An update's effective_batch questions are shared out among the
processes by their cost (Schedule): the costliest first, each to the process
with the least so far, so the step, which waits for the slowest process, is
as short as the questions allow. Each pack's gradients are added, in float64,
to the process's own sums (accumulate); before the optimizer step those sums
are added among the processes, in float64, and made the gradients
(sum_gradients), and each process then makes the same step. A sum in float64
does not depend on its order at the precision of the gradients, so the update
is the one a single GPU makes from the same questions, whichever process read
which and in which order. One GPU sums the same way.
A milestone's rows are shared out the same way and its answers gathered.

A checkpoint holds the adapter, the head, the optimizer, the scheduler and the
trainer's state; a resumed training goes on at its question and step.
start_from starts a new training from a checkpoint folder of another choice
training on the same data, or from a state made outside meepsquared (see
meepsquared._choice.read_start), at question N and optimizer step N /
effective_batch: the trainer is resumed from a checkpoint folder made for it,
whose trainer state says that step, and the tensors and AdamW's state are
copied in by name.

Milestones save the adapter and the head apart and, with milestone_eval,
answer its rows: each row's top candidate, and the count of right ones.
"""

import datetime
import functools
import json
import math
import os
import re
import shutil
import statistics
import tempfile
import time
from pathlib import Path

import torch
from transformers import Trainer, TrainingArguments

from meepsquared import _choice, _milestones, _sessions

# The defaults of a choice job, each stated in the plan with its source
RANK = 16
ALPHA = 32
DROPOUT = 0.05
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]
LEARNING_RATE = 1e-4
HEAD_LEARNING_RATE = 1e-3
EFFECTIVE_BATCH = 4
WARMUP_STEPS = 400
HEAD_ONLY = 500
CANDIDATES_PER_PASS = None
HEAD = "set"
SET_LAYERS = 1
# The plan times one milestone on this many of its rows, spread over them, and scales the time by the tokens read:
# the rows' time is the tokens they read, and answering every row once can take as long as the rest of the plan
MILESTONE_SAMPLE = 64
NONE_OUTPUT = False
WEIGHT_DECAY = 0.0
MAX_GRAD_NORM = 1.0
SCHEDULE = "ramped_linear"
ATTENTION = "sdpa"
# The 4-bit quantization of method "qlora": the reference training's, NF4 computing in bfloat16 without double
# quantization, so that an adapter trained on its base weights trains on the same weights here
QLORA_DTYPE = torch.bfloat16
QLORA_DOUBLE_QUANT = False
# The seed of the head's initial weights (Transformers' default seed)
SEED = 42
REFERENCE = "the setting of the reference choice training on Gemma 4 E4B"
# The format of the measurements a choice plan keeps for a later plan to reuse (measured_key): raised when what the
# time of a step or the memory depends on changes in Meep², so that measurements of other code are not reused
MEASUREMENTS = 5
# The times the plan sums the gradients among the GPUs to time it, after one to warm up
TIMED_SUMS = 5
# The tokens a forward pass holds at most (overrides.pass_tokens, see meepsquared._choice) when the plan times no
# update; timing them, the plan tries PASS_TOKENS_FIRST and halves it until every timed update fits the GPUs'
# memory, the update of the training's largest pass first, down to PASS_TOKENS_LEAST
PASS_TOKENS = 4096
PASS_TOKENS_FIRST = 16384
PASS_TOKENS_LEAST = 512
# The updates the plan times (see time_updates), after one to warm up
TIMED_UPDATES = 12
# The lines of the plan that need the model loaded, which a plan reusing measurements takes from the plan that
# measured them: what they depend on is in the measurements' key
MODEL_DECISIONS = ("loading", "allocator_cap", "weights")
# The metric of a training group's loss (recipe.train_group_column), named as MLflow stores it: Transformers'
# MLflow callback writes every character outside these as "_"
GROUP_LOSS = "loss/{}"
# The metric of an evaluation group's loss: the evaluation rows' "group", as the milestones' scores group them
EVAL_GROUP_LOSS = "eval_loss/{}"
_METRIC_CHARACTERS = re.compile(r"[^0-9A-Za-z_\-\.\ :/]")


def group_metric(group: str, pattern: str = GROUP_LOSS) -> str:
    """The metric of a group's loss (pattern: GROUP_LOSS or EVAL_GROUP_LOSS), as MLflow stores it."""
    return _METRIC_CHARACTERS.sub("_", pattern.format(group))


def check_group_metrics(groups, pattern: str = GROUP_LOSS, which: str = "training") -> dict:
    """{group: metric} of the groups; refused when two groups' metrics are one name."""
    metrics, by_name = {}, {}
    for group in sorted(set(groups)):
        name = group_metric(group, pattern)
        if name in by_name:
            raise ValueError(f"the {which} groups {by_name[name]!r} and {group!r} are both logged as {name!r}: MLflow "
                             "takes letters, digits and _ - . : / and spaces in a metric's name, the others written as "
                             "_; give groups that differ in those")
        by_name[name] = group
        metrics[group] = name
    return metrics


def ramp(step: int, warmup: int, total: int) -> float:
    """The factor of the learning rates at optimizer step `step` (from 0) of `total`: a linear warm-up over `warmup`
    steps, times a linear decay to 0."""
    rise = min(1.0, (step + 1) / warmup) if warmup else 1.0
    return rise * (1 - step / total)


class ChoiceArguments(TrainingArguments):
    """Transformers' TrainingArguments for a chooser: the model stays where it was loaded."""

    @property
    def place_model_on_device(self):
        return False


class Questions(torch.utils.data.Dataset):
    """The questions of a training in order: item i is row i % rows, at position i of the training."""

    def __init__(self, rows: int, count: int, evaluation: bool = False):
        self.rows, self.count, self.evaluation = rows, count, evaluation

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, i: int) -> dict:
        return {"row": i % self.rows, "position": i, "eval": self.evaluation}


def one(batch: list) -> dict:
    """A batch of one item, as it is."""
    if len(batch) != 1:
        raise ValueError(f"a choice batch is one item, not {len(batch)}")
    return batch[0]


class Shares(torch.utils.data.Dataset):
    """The training's items: item k is process k % gpus's share of update k // gpus, as the Trainer's data loader
    gives every gpus-th item to each process."""

    def __init__(self, updates: int, gpus: int):
        self.updates, self.gpus = updates, gpus

    def __len__(self) -> int:
        return self.updates * self.gpus

    def __getitem__(self, k: int) -> dict:
        return {"update": k // self.gpus, "share": k % self.gpus}


def cost_of(reading: dict, coefficients: dict) -> float:
    """The seconds a process takes to read a share (see _choice.pack_reading) and its backward pass, by the plan's
    fitted coefficients: per 1,000 padded tokens, per forward pass, per question, and per share."""
    return (coefficients["tokens"] * reading["tokens"] / 1000 + coefficients["passes"] * reading["passes"]
            + coefficients["questions"] * reading["questions"] + coefficients["share"])


# Before any update is timed, the shares are balanced by the padded tokens they read
BY_TOKENS = {"tokens": 1.0, "passes": 0.0, "questions": 0.0, "share": 0.0}


class Schedule:
    """Which questions each process reads at each update: update u's questions are positions u * effective_batch on,
    row position % rows, shared out among the gpus processes by their cost alone (cost_of of each question read
    alone), the costliest first, each to the process with the least so far, ties to the lower position and the
    lower process. Every process makes the same schedule."""

    def __init__(self, rows: list, effective: int, questions: int, gpus: int, per_pass: int, pass_tokens: int,
                 coefficients: dict):
        self.rows, self.effective, self.questions, self.gpus = rows, effective, questions, gpus
        self.per_pass, self.pass_tokens, self.coefficients = per_pass, pass_tokens, coefficients
        # PyTorch's message when a share of these passes did not fit this process's GPU memory (time_updates)
        self.short = None
        self.single = [cost_of(_choice.pack_reading([r], per_pass, pass_tokens), coefficients) for r in rows]

    @property
    def updates(self) -> int:
        return math.ceil(self.questions / self.effective)

    def positions(self, update: int) -> range:
        return range(update * self.effective, min((update + 1) * self.effective, self.questions))

    def shares(self, update: int) -> list:
        """The positions each process reads at `update`, in order of position."""
        positions = list(self.positions(update))
        found = [[] for _ in range(self.gpus)]
        load = [0.0] * self.gpus
        for p in sorted(positions, key=lambda p: (-self.single[p % len(self.rows)], p)):
            g = min(range(self.gpus), key=lambda g: (load[g], g))
            found[g].append(p)
            load[g] += self.single[p % len(self.rows)]
        return [sorted(share) for share in found]

    def reading(self, positions: list) -> dict:
        return _choice.pack_reading([self.rows[p % len(self.rows)] for p in positions], self.per_pass,
                                    self.pass_tokens)

    def seconds(self, update: int, coefficients: dict) -> float:
        """The slowest process's share of the update, by the coefficients."""
        return max(cost_of(self.reading(share), coefficients) for share in self.shares(update) if share)


class ChoiceTrainer(Trainer):
    """Transformers' Trainer for a chooser (see the module's docstring). settings: rows, eval_rows, head_only,
    effective_batch, learning_rate, head_learning_rate, weight_decay, warmup_steps, config, start (a start_from
    state or None), start_step, gpus, group_metrics ({group: metric} of the rows' "train_group", or None),
    eval_group_metrics ({group: metric} of the evaluation rows' "group", or None).

    With group_metrics, each log of the training's loss also logs each group's metric: the mean loss of that group's
    questions since the last log, summed over the processes; a group without a question since then logs nothing.
    With eval_group_metrics, each evaluation also logs each evaluation group's mean loss, every evaluation row
    counted once over the processes."""

    def __init__(self, *args, settings: dict, **kwargs):
        super().__init__(*args, **kwargs)
        self.settings = settings
        self._start_folder = None
        # Each trained parameter's gradient summed in float64 since the last step (accumulate)
        self._sums = {}
        # {group: [sum of the questions' losses, questions]} since the last log
        self._group_losses = {}
        # {evaluation row: its loss} of the evaluation running
        self._eval_losses = {}
        # compute_loss divides each question's loss by effective_batch itself
        self.loss_is_scaled_for_ga = True
        if settings["gpus"] > 1:
            # Each process keeps its chooser as it is, not wrapped in DistributedDataParallel: the gradients are
            # summed by sum_gradients before the step. DDP would first send the 4-bit weights of process 0 to the
            # others, and its reducer expects a gradient of every adapter parameter, which the head-only questions
            # do not give.
            self.accelerator.prepare_model = lambda model, device_placement=None, evaluation_mode=False: model

    def _sum_gradients(self) -> None:
        if self._sums:
            sum_gradients(list(self.model.trainable().values()), self._sums, self.settings["gpus"])

    def _clip_grad_norm(self, model):
        self._sum_gradients()
        return super()._clip_grad_norm(model)

    def _get_grad_norm(self, model, grad_norm=None):
        # Without clipping, the gradients are summed here, which the Trainer calls before every optimizer step too
        if not (self.args.max_grad_norm and self.args.max_grad_norm > 0):
            self._sum_gradients()
        return super()._get_grad_norm(model, grad_norm=grad_norm)

    def read_share(self, positions: list, record: bool = True, trains=None) -> torch.Tensor:
        """Read the questions at `positions` in packs and run each pack's backward pass: the sum of their losses,
        each divided by effective_batch, detached. A question before head_only trains the head alone; trains
        True reads every one with the adapter training (the plan's timing). record: add each question's loss to
        its training group's."""
        s = self.settings
        chooser = self.model
        rows = s["rows"]
        total = torch.zeros((), device=chooser.device)
        flags = [(p >= s["head_only"]) if trains is None else trains for p in positions]
        for flag in (False, True):
            chosen = [rows[p % len(rows)] for p, f in zip(positions, flags) if f == flag]
            if not chosen:
                continue
            for p in chooser.adapter():
                p.requires_grad_(flag)
            for pack in _choice.packs(chosen, chooser.pass_tokens):
                found = [chosen[i] for i in pack]
                losses = chooser.pack_losses(found, flag)
                if record and s["group_metrics"] is not None:
                    for row, loss in zip(found, losses):
                        totals = self._group_losses.setdefault(row["train_group"], [0.0, 0])
                        totals[0] = totals[0] + loss.detach().float()
                        totals[1] += 1
                loss = torch.stack(losses).sum() / s["effective_batch"]
                self.accelerator.backward(loss)
                accumulate(list(chooser.trainable().values()), self._sums)
                total = total + loss.detach()
        return total

    def training_step(self, model, inputs, num_items_in_batch=None):
        s = self.settings
        rank = torch.distributed.get_rank() if s["gpus"] > 1 else 0
        if int(inputs["share"]) != rank:
            raise RuntimeError(f"process {rank} was given process {int(inputs['share'])}'s share of update "
                               f"{int(inputs['update'])}: the data loader no longer gives every gpus-th item to each")
        model.train()
        # The Trainer logs the mean over the processes of each one's loss, the sum of its questions' losses each
        # divided by effective_batch; times the number of processes, the mean over the update's questions
        return self.read_share(s["schedule"].shares(int(inputs["update"]))[rank]) * s["gpus"]

    def _gathered_group_losses(self) -> dict:
        """{group: [loss sum, questions]} since the last log, summed over the processes; then cleared."""
        own = {g: [float(total), count] for g, (total, count) in self._group_losses.items()}
        self._group_losses = {}
        if self.settings["gpus"] == 1:
            return own
        parts = [None] * self.settings["gpus"]
        torch.distributed.all_gather_object(parts, own)
        summed = {}
        for part in parts:
            for group, (total, count) in part.items():
                into = summed.setdefault(group, [0.0, 0])
                into[0] += total
                into[1] += count
        return summed

    def log(self, logs: dict, *args, **kwargs) -> None:
        # Every process logs the training's loss at each logging step, so every one takes part in the gathering
        if self.settings["group_metrics"] is not None and "loss" in logs:
            metrics = self.settings["group_metrics"]
            logs = {**logs, **{metrics[group]: total / count
                               for group, (total, count) in sorted(self._gathered_group_losses().items())}}
        super().log(logs, *args, **kwargs)

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        index = int(inputs["row"])
        row = self.settings["eval_rows"][index]
        with torch.no_grad():
            loss = self.model.question_loss(row["shared"], row["own"], row["target"], False, row.get("none"))
        if self.settings["eval_group_metrics"] is not None:
            self._eval_losses[index] = float(loss.detach().float())
        return loss.detach(), None, None

    def _eval_group_losses(self) -> dict:
        """{group: mean loss} of the evaluation that ran, each row once: with several processes the Trainer shares
        the rows out and may give a process a row again to even the shares, so the rows are gathered by index."""
        own, self._eval_losses = self._eval_losses, {}
        if self.settings["gpus"] > 1:
            parts = [None] * self.settings["gpus"]
            torch.distributed.all_gather_object(parts, own)
            own = {index: loss for part in parts for index, loss in part.items()}
        rows = self.settings["eval_rows"]
        if len(own) != len(rows):
            raise RuntimeError(f"the evaluation gave the loss of {len(own)} of its {len(rows)} rows")
        sums = {}
        for index, loss in own.items():
            into = sums.setdefault(rows[index].get("group") or _choice.GROUP, [0.0, 0])
            into[0] += loss
            into[1] += 1
        return {group: total / count for group, (total, count) in sums.items()}

    def evaluation_loop(self, *args, **kwargs):
        self._eval_losses = {}
        found = super().evaluation_loop(*args, **kwargs)
        metrics = self.settings["eval_group_metrics"]
        if metrics is not None:
            found.metrics.update({metrics[group]: loss for group, loss in sorted(self._eval_group_losses().items())})
        return found

    def create_optimizer(self, model=None):
        if self.optimizer is None:
            s = self.settings
            self.optimizer = torch.optim.AdamW(
                [{"params": self.model.adapter(), "lr": s["learning_rate"]},
                 {"params": list(self.model.head.parameters()), "lr": s["head_learning_rate"]}],
                lr=s["learning_rate"], weight_decay=s["weight_decay"])
        return self.optimizer

    def create_scheduler(self, num_training_steps: int, optimizer=None):
        if self.lr_scheduler is None:
            self.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
                optimizer if optimizer is not None else self.optimizer,
                functools.partial(ramp, warmup=self.settings["warmup_steps"], total=num_training_steps))
            self._created_lr_scheduler = True
        return self.lr_scheduler

    def _save(self, output_dir=None, state_dict=None) -> None:
        output_dir = output_dir if output_dir is not None else self.args.output_dir
        if self.args.should_save:
            _choice.save(self.model, output_dir, self.settings["config"])

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None) -> None:
        if resume_from_checkpoint == self._start_folder:
            _choice.apply_start(self.model, self.settings["start"])
        else:
            _choice.load(self.model, resume_from_checkpoint)

    def _load_optimizer_and_scheduler(self, checkpoint) -> None:
        if checkpoint is None or checkpoint != self._start_folder:
            super()._load_optimizer_and_scheduler(checkpoint)
            return
        optimizer = getattr(self.optimizer, "optimizer", self.optimizer)
        _choice.apply_start(self.model, self.settings["start"], optimizer)
        # The schedule at the start's step: the rates of that step, and the step the next one counts from
        step = self.settings["start_step"]
        scheduler = self.lr_scheduler
        scheduler.last_epoch = step
        rates = [base * scheduler.lr_lambdas[i](step) for i, base in enumerate(scheduler.base_lrs)]
        for group, rate in zip(optimizer.param_groups, rates):
            group["lr"] = rate
        scheduler._last_lr = rates

    def train(self, resume_from_checkpoint=None, **kwargs):
        """Trains; a training with a start_from state and no checkpoint to resume starts from that state."""
        # The plan's timed steps run compute_loss before the training; their losses are not the training's
        self._group_losses = {}
        if resume_from_checkpoint is not None or self.settings["start"] is None:
            return super().train(resume_from_checkpoint=resume_from_checkpoint, **kwargs)
        from transformers.trainer import TRAINER_STATE_NAME
        from transformers.trainer_callback import ExportableState, TrainerState

        with tempfile.TemporaryDirectory(prefix="meepsquared-start-") as folder:
            # The callbacks' states as the Trainer records them in a state of its own
            state = TrainerState(stateful_callbacks=[cb for cb in self.callback_handler.callbacks + [self.control]
                                                     if isinstance(cb, ExportableState)])
            state.compute_steps(self.args, self.args.max_steps)
            state.global_step = self.settings["start_step"]
            state.max_steps = self.args.max_steps
            state.num_train_epochs = 1
            state.train_batch_size = 1
            state.save_to_json(os.path.join(folder, TRAINER_STATE_NAME))
            self._start_folder = folder
            try:
                return super().train(resume_from_checkpoint=folder, **kwargs)
            finally:
                self._start_folder = None


# How often, in seconds, a milestone's count of answered rows is written while it answers them
PROGRESS_SECONDS = 10.0


class MilestoneProgress:
    """How many rows of a milestone the processes have answered, and how many of those answers are right by group
    (the rows' "group", as _choice.score counts them), written in the status file while they answer them
    (milestone_running), at most every PROGRESS_SECONDS. rows: all the milestone's rows; with several GPUs each
    process answers every gpus-th row from its rank (share_answers) and writes its own counts into
    <output>/milestones/step-<N>.answered/<rank>; the first process, the one with the status file, writes their
    sum."""

    def __init__(self, output, step: int, rows: list, rank: int, gpus: int, status, started_at: str,
                 clock=time.monotonic):
        self.step, self.rows, self.rank, self.gpus, self.status = step, len(rows), rank, gpus, status
        self.own = rows[rank::gpus] if gpus > 1 else rows
        self.started_at, self.every, self.clock = started_at, PROGRESS_SECONDS, clock
        self.counts = _milestones.folder(output, step).with_name(f"step-{step}.answered")
        self.answered, self.groups, self.written = 0, {}, None
        if gpus > 1:
            self.counts.mkdir(parents=True, exist_ok=True)
        self._write()

    def __call__(self, answered: int, best: int) -> None:
        """answered: this process's rows answered so far; best: the top candidate of the last of them."""
        row = self.own[answered - 1]
        counts = self.groups.setdefault(row.get("group") or _choice.GROUP, {"right": 0, "of": 0})
        counts["right"] += int(bool(row["right"][best]))
        counts["of"] += 1
        self.answered = answered
        if self.clock() - self.written >= self.every:
            self._write()

    def _counts(self, rank: int) -> dict:
        path = self.counts / str(rank)
        # A process that has not written its counts yet has answered no row
        return json.loads(path.read_text()) if path.exists() else {"answered": 0, "groups": {}}

    def _write(self) -> None:
        self.written = self.clock()
        own = {"answered": self.answered, "groups": self.groups}
        if self.gpus > 1:
            _sessions.write_json(self.counts / str(self.rank), own)
        if self.status is None:
            return
        every = [own] if self.gpus == 1 else [self._counts(r) for r in range(self.gpus)]
        groups = {}
        for counts in every:
            for group, figures in counts["groups"].items():
                total = groups.setdefault(group, {"right": 0, "of": 0})
                total["right"] += figures["right"]
                total["of"] += figures["of"]
        self.status.update(milestone_running={"step": self.step, "answered": sum(c["answered"] for c in every),
                                              "rows": self.rows, "groups": dict(sorted(groups.items())),
                                              "started_at": self.started_at})

    def close(self) -> None:
        """Called by every process once all have answered: the first one removes the counts."""
        if self.status is not None:
            shutil.rmtree(self.counts, ignore_errors=True)


class ChoiceMilestones(_milestones.Milestones):
    """At the end of each milestone's step: the adapter and the head saved apart in <output>/milestones/step-<N> and,
    with rows, each row's top candidate and every candidate's probability (ANSWERS) and the count of right ones by
    group, recorded in milestone.json
    and logged as milestone/<group>/right and milestone/<group>/of. earlier: the milestone records of a start_from
    state, listed before this training's."""

    def __init__(self, trainer, output, at: list, found, config: dict, earlier: list, status=None, report=None,
                 answering=None):
        super().__init__(trainer, output, at, found, None, status=status, report=report)
        self.config, self.earlier = config, list(earlier)
        # (method, chooser): the second copy of the base that answers the rows (TrainingJob.milestone_weights)
        self.answering = answering

    def records(self) -> list:
        return self.earlier + super().records()

    def on_step_end(self, args, state, control, model=None, **kwargs):
        # With several GPUs every process comes here: the first one saves and writes, and each one answers its share
        # of the rows. The first one renames the milestone's folder only once every process has answered, so each
        # finds it not done.
        step = state.global_step
        if step not in self.at or _milestones.done(self.output, step) is not None:
            return
        first = state.is_world_process_zero
        if self.found is None and not first:
            return
        began = time.perf_counter()
        started_at = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
        chooser = self.trainer.model
        final = _milestones.folder(self.output, step)
        partial = final.with_name(final.name + ".partial")
        if first:
            shutil.rmtree(partial, ignore_errors=True)
            _choice.save(chooser, partial, self.config)
        parts = {"saving": round(time.perf_counter() - began, 1)}
        record = {"step": step, "planned_steps": state.max_steps, "folder": str(final)}
        if self.found is not None:
            answerer = chooser
            if self.answering is not None:
                method, answerer = self.answering
                _choice.copy_trainable(chooser, answerer)
                record["weights"] = method
            gpus = self.trainer.settings["gpus"]
            rank = torch.distributed.get_rank() if gpus > 1 else 0
            progress = MilestoneProgress(self.output, step, self.found, rank, gpus,
                                         self.status if first else None, started_at)
            try:
                found = share_answers(answerer, self.found, gpus, progress)
            finally:
                progress.close()
            if not first:
                return
            with (partial / _choice.ANSWERS).open("w") as f:
                for row, (best, probability, every) in zip(self.found, found):
                    f.write(json.dumps({"group": row.get("group") or _choice.GROUP, "chosen": best,
                                        "probability": round(probability, 6), "right": bool(row["right"][best]),
                                        "probabilities": [round(x, 6) for x in every]})
                            + "\n")
            record["scores"] = _choice.score(self.found, found)
            record["rows"] = len(self.found)
            parts["answering"] = round(time.perf_counter() - began - parts["saving"], 1)
        record["seconds"] = round(time.perf_counter() - began, 1)
        record["seconds_of"] = parts
        (partial / "milestone.json").write_text(json.dumps(record, indent=2))
        shutil.rmtree(final, ignore_errors=True)
        partial.rename(final)
        self.seconds = record["seconds"]
        if self.report is not None:
            self.report.evaluating += time.perf_counter() - began
        if record.get("scores"):
            # Logging resets the step's own log, which the trainer writes after this callback: it is kept
            logs_the_step = control.should_log
            self.trainer.log({f"milestone/{group}/{metric}": value
                              for group, figures in record["scores"].items() for metric, value in figures.items()})
            self.trainer.control.should_log = logs_the_step
        self._report(state)


def _language_model_targets(model, names: list) -> list:
    """The full names of the linear layers named one of `names`, outside the vision, audio and image modules."""
    return [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and n.rsplit(".", 1)[-1] in names
            and not any(tower in n for tower in _choice.TOWERS)]


def _load(job, decisions: list):
    """The model as an SFT job loads it, with the choice's attention and without Liger; and the loading
    decisions."""
    from meepsquared.job import Decision, _decide
    from meepsquared.models import MeepLanguageModel

    overrides = job.overrides
    if not isinstance(job.model, str):
        model = job.model
        if getattr(model, "_meepsquared", None) is None:
            raise TypeError("model: a loaded model must come from MeepLanguageModel.from_pretrained")
        if hasattr(model, "peft_config"):
            raise ValueError("model already has adapters; give it without them, and the job adds LoRA")
        if overrides.attention is not None:
            raise ValueError("overrides.attention is a loading choice, and the model is loaded already")
        loaded_as = ("qlora" if getattr(model, "is_loaded_in_4bit", False)
                     else "fp8" if model._meepsquared.get("fp8", False)
                     else "nvfp4" if model._meepsquared.get("nvfp4", False) else "lora")
        if loaded_as != job.method:
            raise ValueError(f"method={job.method!r}, and the model was loaded for {loaded_as!r}")
        decisions.append(Decision("loading", "loading", "given", "the model as given, loaded by the caller"))
        decisions.append(Decision("attention", "attention", model.config._attn_implementation,
                                  str(model.config._attn_implementation), "as the model was loaded"))
        return model
    attention = overrides.attention if overrides.attention is not None else ATTENTION
    four_bit = {"dtype": QLORA_DTYPE, "double_quant": QLORA_DOUBLE_QUANT} if job.method == "qlora" else {}
    model, _ = MeepLanguageModel.from_pretrained(job.model, load_in_4bit=job.method == "qlora",
                                                 load_in_fp8=job.method == "fp8",
                                                 load_in_nvfp4=job.method == "nvfp4", liger=False,
                                                 attn_implementation=attention, **four_bit)
    device = next(model.parameters()).device
    decisions.append(Decision("loading", "loading", "whole", f"to {device}", "as an SFT job loads it, without Liger: "
                              "the hidden states are read, not the language model's loss"))
    if model._meepsquared.get("allocator_cap"):
        cap = model._meepsquared["allocator_cap"]
        decisions.append(Decision("allocator_cap", "allocator cap", cap, f"{cap / 2**30:.1f} GiB",
                                  "the system's available memory less 4 GiB for the page cache and the machine's "
                                  "daemons; an overflow is this process's error, not the machine's"))
    decisions.append(_decide("attention", "attention", overrides.attention, ATTENTION, str,
                             "the candidates are read after the shared cache, right-padded, with a mask"))
    return model


def milestone_sample(rows: list) -> list:
    """At most MILESTONE_SAMPLE of the rows, spread evenly over them."""
    if len(rows) <= MILESTONE_SAMPLE:
        return list(rows)
    return [rows[i * len(rows) // MILESTONE_SAMPLE] for i in range(MILESTONE_SAMPLE)]


def attention_of(job) -> str:
    return job.overrides.attention if job.overrides.attention is not None else ATTENTION


def _answering_chooser(job, method: str, attention: str, rank: int, alpha: int, names: list, kind: str,
                       set_layers: int, none_output: bool, per_pass: int, pad_id: int):
    """A second copy of the base loaded as `method`, with the same adapter's shape and head, frozen, in evaluation
    mode: the milestones' rows are answered on it once the training's adapter and head are copied in."""
    from meepsquared.models import MeepLanguageModel

    four_bit = {"dtype": QLORA_DTYPE, "double_quant": QLORA_DOUBLE_QUANT} if method == "qlora" else {}
    model, _ = MeepLanguageModel.from_pretrained(job.model, load_in_4bit=method == "qlora",
                                                 load_in_fp8=method == "fp8", load_in_nvfp4=method == "nvfp4",
                                                 liger=False, attn_implementation=attention, **four_bit)
    for p in model.parameters():
        p.requires_grad_(False)
    peft = MeepLanguageModel.get_peft_model(model, r=rank, lora_alpha=alpha, lora_dropout=0.0,
                                            target_modules=_language_model_targets(model, names),
                                            use_gradient_checkpointing=False, fused_lora=False, compile_layers=False)
    decoder = peft.get_base_model().get_decoder()
    head = _choice.build_head(decoder.config.hidden_size, kind, set_layers,
                              none_output).to(next(decoder.parameters()).device)
    answering = _choice.Chooser(peft, decoder, head, kind, per_pass, pad_id)
    for p in answering.parameters():
        p.requires_grad_(False)
    return answering.eval()


def measured_key(job) -> dict:
    """What the time of a step and the memory depend on, besides the GPU and the data's longest question: a later
    plan reuses them only when its job gives the same."""
    recipe = job.recipe
    kind = recipe.choice_head if recipe.choice_head is not None else HEAD
    return {"format": MEASUREMENTS,
            "model": job.model if isinstance(job.model, str) else str(job.model.config._name_or_path),
            "method": job.method, "attention": attention_of(job),
            "rank": recipe.rank if recipe.rank is not None else RANK,
            "targets": list(recipe.targets if recipe.targets is not None else TARGETS), "head": kind,
            "set_layers": ((recipe.set_layers if recipe.set_layers is not None else SET_LAYERS) if kind == "set"
                           else None),
            "none_output": recipe.none_output if recipe.none_output is not None else NONE_OUTPUT,
            "candidates_per_pass": (recipe.candidates_per_pass if recipe.candidates_per_pass is not None
                                    else CANDIDATES_PER_PASS),
            "pass_tokens": job.overrides.pass_tokens,
            "gpus": gpus_of(job)}


KEY_NAMES = {"format": "Meep²'s measurement format", "model": "the model", "method": "the method",
             "attention": "the attention", "rank": "the LoRA rank", "targets": "the LoRA targets", "head": "the head",
             "set_layers": "the set layers", "none_output": "the none output",
             "candidates_per_pass": "the candidates per pass", "pass_tokens": "the tokens per forward pass",
             "gpus": "the number of GPUs"}


def _priced_text(coefficients: dict, step: float, gpus: int) -> str:
    """How every planned update is priced, for the plan's line "time"."""
    c = coefficients
    share = (f"{c['tokens']:.3f} s per 1,000 padded tokens read, {c['passes']:.3f} s per forward pass, "
             f"{c['questions']:.3f} s per question and {c['share']:.3f} s per share, fitted to the timed shares")
    if gpus == 1:
        return (f"each update priced from the tokens and passes its questions read: {share}; and {step:.2f} s for the "
                "step")
    return (f"each update priced at its slowest GPU's share, from the tokens and passes the share's questions read: "
            f"{share}; and {step:.2f} s to sum the gradients among the GPUs and step")


def _rows_shared(gpus: int) -> str:
    return f", the rows shared out among the {gpus} GPUs" if gpus > 1 else ""


def gpus_of(job) -> int:
    return job.gpus if job.gpus is not None else 1


def join_launch(gpus: int) -> None:
    """Checks this process is one of a launch of `gpus` processes; with several, puts it on its GPU (LOCAL_RANK) and
    joins their process group: NCCL among GPUs, Gloo among processes on the CPU."""
    launched = int(os.environ.get("WORLD_SIZE", 1))
    if launched != gpus:
        raise ValueError(f"gpus={gpus}, and this process is one of a launch of {launched}: launch the job with "
                         f"torchrun --nproc_per_node {gpus}" if gpus > 1 else
                         f"this process is one of a launch of {launched}, and the job trains on one GPU: give gpus="
                         f"{launched}")
    if gpus == 1:
        return
    import torch.distributed as dist

    if dist.is_initialized():
        return
    if torch.cuda.is_available():
        local = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local)
        dist.init_process_group("nccl", device_id=torch.device("cuda", local))
    else:
        dist.init_process_group("gloo")


def _device():
    return torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")


def accumulate(parameters: list, sums: dict) -> None:
    """Each parameter's gradient added, in float64, to its sum in `sums` (by id), and taken off the parameter."""
    with torch.no_grad():
        for p in parameters:
            if p.grad is None:
                continue
            if id(p) in sums:
                sums[id(p)].add_(p.grad.to(torch.float64))
            else:
                sums[id(p)] = p.grad.to(torch.float64)
            p.grad = None


def sum_gradients(parameters: list, sums: dict, gpus: int) -> None:
    """Each parameter's gradient made from its float64 sum (accumulate), summed over the gpus processes of the
    launch in float64, in its own dtype; `sums` is emptied. A parameter no process has a sum for keeps no gradient,
    so that the optimizer leaves it as one GPU would (the adapter during the head-only questions); one that some
    processes lack a sum for counts zero there."""
    if gpus > 1:
        import torch.distributed as dist

        device = parameters[0].device
        found = torch.tensor([id(p) in sums for p in parameters], dtype=torch.int32, device=device)
        dist.all_reduce(found, op=dist.ReduceOp.MAX)
        summed = [p for p, f in zip(parameters, found.tolist()) if f]
        if summed:
            flat = torch.cat([(sums[id(p)] if id(p) in sums else torch.zeros_like(p, dtype=torch.float64)).reshape(-1)
                              for p in summed])
            dist.all_reduce(flat)
            parts = flat.split([p.numel() for p in summed])
        else:
            parts = []
    else:
        summed = [p for p in parameters if id(p) in sums]
        parts = [sums[id(p)] for p in summed]
    for p, part in zip(summed, parts):
        p.grad = part.view_as(p).to(p.dtype)
    sums.clear()


def _most(values: list) -> list:
    """The largest of each value over the processes of the launch; None stays None."""
    import torch.distributed as dist

    if not dist.is_initialized() or dist.get_world_size() == 1:
        return list(values)
    found = torch.tensor([-1.0 if v is None else float(v) for v in values], dtype=torch.float64, device=_device())
    dist.all_reduce(found, op=dist.ReduceOp.MAX)
    return [None if v is None else type(v)(f) for v, f in zip(values, found.tolist())]


def share_answers(chooser, rows: list, gpus: int, progress=None) -> list:
    """_choice.answer of the rows, each process of the launch answering every gpus-th row from its rank, and every
    process given all the answers in the rows' order. progress is called with the count of this process's rows
    answered and the top candidate of the last one (see _choice.answer)."""
    if gpus == 1:
        return _choice.answer(chooser, rows, progress)
    import torch.distributed as dist

    rank = dist.get_rank()
    parts = [None] * gpus
    dist.all_gather_object(parts, _choice.answer(chooser, rows[rank::gpus], progress))
    found = [None] * len(rows)
    for r, part in enumerate(parts):
        found[r::gpus] = part
    return found


def _time_sums(chooser) -> float:
    """The median seconds of summing the adapter's and the head's gradients among the GPUs, timed TIMED_SUMS
    times after one to warm up; the gradients are cleared after."""
    parameters = list(chooser.trainable().values())
    times = []
    cuda = parameters[0].device.type == "cuda"
    for i in range(TIMED_SUMS + 1):
        if cuda:
            torch.cuda.synchronize()
        sums = {id(p): torch.zeros_like(p, dtype=torch.float64) for p in parameters}
        began = time.perf_counter()
        sum_gradients(parameters, sums, gpus=2)
        if cuda:
            torch.cuda.synchronize()
        if i:
            times.append(time.perf_counter() - began)
    for p in parameters:
        p.grad = None
    return statistics.median(times)


def timed_updates(schedule: Schedule, first: int, count: int) -> list:
    """The updates the plan times, from `first` on: first the one whose share holds the largest pass (see
    _choice.pack_reading), then the one holding the question of the most tokens read, the one whose slowest share
    reads the most padded tokens, and others spread over the updates' slowest shares, ordered by those tokens;
    `count` in all when there are as many."""
    updates = range(first, schedule.updates)
    rows = schedule.rows
    tokens = {u: max(schedule.reading(share)["tokens"] for share in schedule.shares(u) if share) for u in updates}
    largest = max(updates, key=lambda u: (max(_choice.tokens_read(rows[p % len(rows)])
                                              for p in schedule.positions(u)), -u))
    widest = max(updates, key=lambda u: (max(schedule.reading(share)["largest"] for share in schedule.shares(u)
                                             if share), -u))
    ordered = sorted(updates, key=lambda u: (tokens[u], u))
    candidates = [largest, ordered[-1]] + [ordered[min(len(ordered) - 1, int((i + 0.5) * len(ordered) / count))]
                                           for i in range(count)]
    # The update of the training's largest pass first: it is the one that may not fit
    chosen = [widest]
    for u in candidates:
        if len(chosen) >= count:
            break
        if u not in chosen:
            chosen.append(u)
    return chosen


def fit_shares(points: list) -> dict:
    """The coefficients of cost_of fitted by least squares to timed shares ((reading, seconds) each). A coefficient
    the fit makes negative is left out (0) and the rest fitted again, so that no share is priced below its parts."""
    names = ["tokens", "passes", "questions", "share"]
    kept = list(names)
    while True:
        rows = [[(r["tokens"] / 1000 if n == "tokens" else 1.0 if n == "share" else r[n]) for n in kept]
                for r, _ in points]
        found = torch.linalg.lstsq(torch.tensor(rows, dtype=torch.float64),
                                   torch.tensor([[t] for _, t in points], dtype=torch.float64)).solution
        values = dict(zip(kept, (float(v) for v in found[:, 0])))
        negative = [n for n in kept if values[n] < 0]
        if not negative:
            return {n: values.get(n, 0.0) for n in names}
        kept.remove(negative[0])


def time_updates(trainer, schedule: Schedule, updates: list) -> dict:
    """Time the updates: each process reads its share of each (Schedule) and runs its backward passes, the adapter
    training, and the gradients are summed, clipped and stepped by an optimizer of the trainer's kind; one update
    before them warms up. The trained weights, their gradients and the RNG states are put back after. None when a
    share did not fit a GPU's memory: every process learns it before the gradients are summed, and stops.

    Returns "points", every process's (reading, seconds) of each timed share; "step", the median seconds of summing,
    clipping and the optimizer's step, the slowest process's; "peak_gpu_bytes" and "peak_host_bytes", the most any
    process held; "coefficients", fit_shares of the points."""
    from meepsquared import _sessions, _unified_memory

    chooser = trainer.model
    device = chooser.device
    cuda = device.type == "cuda"
    gpus = trainer.settings["gpus"]
    rank = torch.distributed.get_rank() if gpus > 1 else 0
    trained = list(chooser.trainable().values())
    kept = [p.detach().clone() for p in trained]
    cpu_rng = torch.random.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if cuda else None
    optimizer = torch.optim.AdamW(trained, lr=trainer.args.learning_rate)
    max_norm = trainer.args.max_grad_norm

    def clock() -> float:
        if cuda:
            torch.cuda.synchronize(device)
        return time.perf_counter()

    points, steps = [], []
    # On a GPU that shares the system's memory, whether the process's resident memory counts the GPU's allocations
    # (as _sessions.time_steps measures it): when it does not, a job's memory request adds the GPU's peak
    shared = cuda and _unified_memory.shares_system_memory(device.index or 0)
    host_holds_gpu = None
    chooser.train()
    try:
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        if shared:
            reserved_before, resident_before = torch.cuda.memory_reserved(device), _sessions.resident_bytes()
        for i, update in enumerate([updates[0]] + updates):
            share = schedule.shares(update)[rank]
            began = clock()
            short = False
            if share:
                try:
                    trainer.read_share(share, record=False, trains=True)
                except torch.OutOfMemoryError as error:
                    short = True
                    schedule.short = str(error).splitlines()[0]
            if _most([1.0 if short else 0.0])[0]:
                return None
            read = clock()
            trainer._sum_gradients()
            if max_norm and max_norm > 0:
                torch.nn.utils.clip_grad_norm_(trained, max_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            stepped = clock()
            if i and share:
                points.append((schedule.reading(share), read - began))
            if i:
                steps.append(stepped - read)
        peak_gpu = torch.cuda.max_memory_reserved(device) if cuda else None
        peak_host = _sessions.peak_resident_bytes()
        if shared:
            # The GPU's allocations count in the process's resident memory when it grew by at least half of them
            grown = torch.cuda.memory_reserved(device) - reserved_before
            host_holds_gpu = grown > 0 and _sessions.resident_bytes() - resident_before >= grown / 2
    finally:
        with torch.no_grad():
            for parameter, saved in zip(trained, kept):
                parameter.copy_(saved)
                parameter.grad = None
        trainer._sums.clear()
        del optimizer
        for p in chooser.adapter():
            p.requires_grad_(True)
        torch.random.set_rng_state(cpu_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
        if cuda:
            torch.cuda.empty_cache()
    if gpus > 1:
        parts = [None] * gpus
        torch.distributed.all_gather_object(parts, points)
        points = [point for part in parts for point in part]
    step, peak_gpu, peak_host = _most([statistics.median(steps), peak_gpu, peak_host])
    return {"points": points, "step": step, "peak_gpu_bytes": peak_gpu, "peak_host_bytes": peak_host,
            "host_holds_gpu": host_holds_gpu, "coefficients": fit_shares(points)}


def reuse(job, earlier, reused_from: str = ""):
    """The plan of `job` with the measurements of the earlier plan, without loading the model or measuring (see
    TrainingJob.plan). MeasureAgain when they do not hold: what they depend on changed (measured_key); the data's
    longest question reads more tokens than the one measured, whose memory bounds the job's; or the job answers
    milestone rows with weights the earlier plan timed none with."""
    from meepsquared.job import MeasureAgain

    found = earlier.measurements
    key = measured_key(job)
    changed = [KEY_NAMES[k] for k in key if key[k] != found["key"].get(k)]
    if changed:
        raise MeasureAgain(f"{', '.join(changed)} changed, which the time of a step and the memory depend on")
    return prepare(job, found, reused_from).plan


def _weights_decision(job, model):
    from meepsquared.job import Decision

    dtype_name = str(model.get_input_embeddings().weight.dtype).removeprefix("torch.")
    if job.method == "qlora":
        nf4 = model._meepsquared.get("nf4_experts")
        experts = (f"; its {nf4['stacks']} expert stacks NF4 too, {nf4['bytes'] / 2**30:.1f} GiB, each dequantized "
                   "for its product" if nf4 else "")
        return Decision("weights", "weights", job.method,
                        f"4-bit NF4 without double quantization, computing in {dtype_name}{experts}; the head in "
                        "float32", "the quantization the reference training used")
    if job.method == "fp8":
        return Decision("weights", "weights", job.method,
                        f"the frozen linear layers of the decoder in FP8 (e4m3, one scale per tensor), their products "
                        f"on the FP8 tensor cores, computing in {dtype_name}; the head in float32",
                        "method fp8 (see meepsquared._fp8); the adapters, embeddings, norms and routers stay in "
                        f"{dtype_name}")
    if job.method == "nvfp4":
        return Decision("weights", "weights", job.method,
                        f"the frozen linear layers of the decoder and their inputs in NVFP4 (Transformer Engine), "
                        f"their forward products on the FP4 tensor cores, the gradients in {dtype_name}; the head in "
                        "float32",
                        "method nvfp4 (see meepsquared._nvfp4); the adapters, embeddings, norms and routers stay in "
                        f"{dtype_name}")
    return Decision("weights", "weights", job.method, dtype_name, f"method {job.method}; the head in float32")


def prepare(job, reusing: dict = None, reused_from: str = ""):
    """A choice job's plan and trainer (see the module's docstring); returns the job's _Prepared.

    reusing: the measurements of an earlier plan whose key is this job's (see reuse). The plan is then made without
    the model, which is not loaded: the lines that need it are the measuring plan's, the times and the memory are its
    measurements, and the rest is decided as with the model. The _Prepared holds no model and no trainer."""
    from meepsquared import _allocator, _sessions
    from meepsquared import job as m2_job
    from meepsquared.job import (EVALUATIONS, PREPROCESSED, RESUMED, TIMED_STEPS, Decision, MeasureAgain, Plan,
                                 _decide, _gib, _ordered, _Prepared, _reused_decision, _say, _steps_text)
    from meepsquared.models import MeepLanguageModel, load_tokenizer

    recipe, overrides = job.recipe, job.overrides
    gpus = gpus_of(job)
    effective = recipe.effective_batch if recipe.effective_batch is not None else EFFECTIVE_BATCH
    if effective % gpus:
        raise ValueError(f"effective_batch {effective} is not shared out evenly among {gpus} GPUs: give a multiple of "
                         f"{gpus}")
    if reusing is None:
        join_launch(gpus)
    elif int(os.environ.get("WORLD_SIZE", 1)) > 1:
        raise ValueError("a plan from an earlier plan's measurements loads no model, and is made in one process")
    output = job._output(job.model)
    first = {d["name"]: d for d in job._first["decisions"]} if job._first is not None else None
    decisions = []

    # The rows, encoded once (see meepsquared._choice.preprocess)
    tokenizer = job.tokenizer if job.tokenizer is not None else load_tokenizer(job.model)
    if tokenizer.pad_token_id is None:
        raise ValueError("the tokenizer has no pad token, which pads the candidates read together")
    folder = job.preprocessed
    if folder is None:
        folder = _choice.preprocess(job, Path(output) / PREPROCESSED, say=_say).folder
    rows, eval_rows, report = _choice.open_folder(folder, _choice.inputs(job, tokenizer))
    group_metrics = None
    if recipe.train_group_column is not None:
        missing = next((i for i, r in enumerate(rows) if not r.get("train_group")), None)
        if missing is not None:
            raise ValueError(f"data row {missing}: recipe.train_group_column is {recipe.train_group_column!r}, and the "
                             f"preprocessed row has no group; preprocess the data again with it")
        group_metrics = check_group_metrics(r["train_group"] for r in rows)
    # The evaluation's loss by group when its rows are grouped; rows without a group are counted as GROUP, as the
    # milestones' scores count them
    eval_group_metrics = None
    if eval_rows is not None and any(r.get("group") for r in eval_rows):
        eval_group_metrics = check_group_metrics((r.get("group") or _choice.GROUP for r in eval_rows),
                                                 EVAL_GROUP_LOSS, "evaluation")
    none_output = recipe.none_output if recipe.none_output is not None else NONE_OUTPUT
    if none_output:
        for where, found in (("data", rows), ("eval_data", eval_rows or [])):
            missing = next((i for i, r in enumerate(found) if r.get("none") is None), None)
            if missing is not None:
                raise ValueError(f"{where} row {missing}: 'none' is required with the head's none output: the index "
                                 "of the candidate that says no candidate applies")
    sizes = [_choice.tokens_read(r) for r in rows]
    if reusing is not None and max(sizes) > reusing["steps"]["largest_tokens"]:
        raise MeasureAgain(f"the data's longest question reads {max(sizes):,} tokens, more than the "
                           f"{reusing['steps']['largest_tokens']:,} of the one measured, whose memory bounds the job's")

    # The model, the adapter and the head
    rank = recipe.rank if recipe.rank is not None else RANK
    alpha = recipe.alpha if recipe.alpha is not None else ALPHA
    dropout = recipe.dropout if recipe.dropout is not None else DROPOUT
    names = recipe.targets if recipe.targets is not None else TARGETS
    kind = recipe.choice_head if recipe.choice_head is not None else HEAD
    set_layers = recipe.set_layers if recipe.set_layers is not None else SET_LAYERS
    per_pass = recipe.candidates_per_pass if recipe.candidates_per_pass is not None else CANDIDATES_PER_PASS
    # The tokens a pass holds: the person's, else PASS_TOKENS until the plan has measured the memory
    pass_tokens = overrides.pass_tokens if overrides.pass_tokens is not None else PASS_TOKENS
    chooser = model = None
    if reusing is None:
        model = _load(job, decisions)
        decisions.append(_weights_decision(job, model))
        targets = _language_model_targets(model, names)
        if not targets:
            raise ValueError(f"no linear layer of the language model is named one of {names}")
        for p in model.parameters():
            p.requires_grad_(False)
        peft = MeepLanguageModel.get_peft_model(model, r=rank, lora_alpha=alpha, lora_dropout=dropout,
                                                target_modules=targets, use_gradient_checkpointing=False,
                                                fused_lora=False, compile_layers=False)
        decoder = peft.get_base_model().get_decoder()
        device = next(decoder.parameters()).device
        torch.manual_seed(SEED)
        head = _choice.build_head(decoder.config.hidden_size, kind, set_layers, none_output).to(device)
        chooser = _choice.Chooser(peft, decoder, head, kind, per_pass, tokenizer.pad_token_id, pass_tokens)
        if gpus > 1:
            # The adapter's initial weights are drawn at random on each process: process 0's are every process's
            import torch.distributed as dist

            for parameter in chooser.trainable().values():
                dist.broadcast(parameter.data, 0)
        model_name = job.model if isinstance(job.model, str) else str(model.config._name_or_path)
        target_count, cuda = len(targets), device.type == "cuda"
    else:
        # Reusing measurements, the lines that need the model are the measuring plan's: what they depend on is in
        # the measurements' key
        decisions.extend(Decision(**d) for d in reusing["facts"]["decisions"])
        if isinstance(job.model, str):
            decisions.append(_decide("attention", "attention", overrides.attention, ATTENTION, str,
                                     "the candidates are read after the shared cache, right-padded, with a mask"))
        else:
            decisions.append(Decision("attention", "attention", attention_of(job), attention_of(job),
                                      "as the model was loaded"))
        model_name, target_count, cuda = reusing["key"]["model"], reusing["facts"]["targets"], reusing["facts"]["cuda"]
    config = {"head": kind, "set_layers": set_layers, "none_output": none_output, "model": model_name,
              "method": job.method,
              "candidates_per_pass": per_pass}
    if chooser is not None:
        chooser._meepsquared = {"choice": config}
    decisions.append(_decide("rank", "LoRA rank", recipe.rank, RANK, str, REFERENCE))
    decisions.append(_decide("alpha", "LoRA alpha", recipe.alpha, ALPHA, str, REFERENCE))
    decisions.append(_decide("dropout", "LoRA dropout", recipe.dropout, DROPOUT, str, REFERENCE))
    decisions.append(_decide("targets", "targets", recipe.targets, TARGETS, ", ".join,
                             f"the attention's projections of the language model, its vision, audio and image "
                             f"modules left out: {target_count} layers"))
    head_text = {"set": "the set head: a LayerNorm, a scalar score, and an attention over the question's candidates",
                 "scalar": "a LayerNorm and a scalar score of each candidate alone"}
    decisions.append(_decide("choice_head", "head", recipe.choice_head, HEAD, head_text.get,
                             "the score of a candidate from the last state of its reading"))
    if kind == "set":
        decisions.append(_decide("set_layers", "set layers", recipe.set_layers, SET_LAYERS,
                                 lambda n: f"{n} attention layer{'s' if n != 1 else ''} over the candidates"
                                           + (", each over the previous one's output" if n > 1 else ""),
                                 REFERENCE))
    decisions.append(_decide("candidates_per_pass", "per pass", recipe.candidates_per_pass, CANDIDATES_PER_PASS,
                             lambda n: (f"at most {n} candidates of a question read in one pass" if n is not None
                                        else "a question's candidates read together as the pass's tokens allow"),
                             "each candidate reads its question's shared text once a pass (see pass tokens), so "
                             "only the tokens limit a pass"))
    decisions.append(_decide("none_output", "none output", recipe.none_output, NONE_OUTPUT,
                             lambda on: ("a separate output of the probability that no candidate applies, from the "
                                         "none candidate's state beside the others' largest; above 0.5 the answer is "
                                         "the none candidate, else the choice among the others" if on else "none: "
                                         "the none candidate, if any, is one of the candidates"),
                             "the head of the reference choice training has none"))

    # The length, and a start from a saved state
    questions = job.steps * effective if job.steps is not None else math.ceil((job.epochs or 1) * len(rows))
    total = math.ceil(questions / effective)
    start, start_step = None, 0
    if job.start_from is not None:
        start = _choice.read_start(job.start_from, effective)
        # Without the model the state's tensors are not checked against it here; the training checks them
        if chooser is not None:
            _choice.check_start(chooser, start)
        examples = start["examples"]
        if start.get("planned_steps") is not None and start["planned_steps"] != total:
            raise ValueError(f"start_from: the training that saved {job.start_from} has {start['planned_steps']} "
                             f"steps, and this one {total}: not the same data, length or effective_batch")
        if examples % effective:
            raise ValueError(f"start_from: {examples} questions are not whole optimizer steps of {effective}")
        if examples >= questions:
            raise ValueError(f"start_from: {examples} questions done, and the training has {questions}")
        start_step = examples // effective
        value = {"file": str(job.start_from), "examples": examples, "step": start_step}
        if first is not None:
            text = (f"a resumed session: it goes on from its checkpoint in {output}; the training began at question "
                    f"{examples:,}, step {start_step}, of {job.start_from}")
        else:
            text = (f"question {examples:,}, step {start_step} of {total}, from {job.start_from}: its adapter, head "
                    "and AdamW state; the questions before it are not read")
        decisions.append(Decision("start_from", "start", value, text, "start_from"))
    else:
        decisions.append(Decision("start_from", "start", None, "the first question, the head and adapter new",
                                  "no start_from given"))

    # Learning
    rate = recipe.learning_rate if recipe.learning_rate is not None else LEARNING_RATE
    head_rate = recipe.head_learning_rate if recipe.head_learning_rate is not None else HEAD_LEARNING_RATE
    # The reference's warm-up, at most a share of the planned steps as an SFT job's (job.warmup_steps): a warm-up
    # longer than the run keeps the learning rates far below their peak for all of it
    warmup_auto = min(WARMUP_STEPS, int(m2_job.WARMUP_SHARE * total))
    warmup = recipe.warmup_steps if recipe.warmup_steps is not None else warmup_auto
    head_only = recipe.head_only if recipe.head_only is not None else HEAD_ONLY
    weight_decay = recipe.weight_decay if recipe.weight_decay is not None else WEIGHT_DECAY
    max_grad_norm = recipe.max_grad_norm if recipe.max_grad_norm is not None else MAX_GRAD_NORM
    decisions.append(_decide("effective_batch", "batch", recipe.effective_batch, EFFECTIVE_BATCH,
                             lambda n: f"{n} questions per update", REFERENCE))
    decisions.append(_decide("gpus", "GPUs", job.gpus, 1,
                             lambda n: "one" if n == 1 else
                             f"{n}, each with its own copy of the model: each update's {effective} questions shared "
                             "out among them by their cost (see shares), and the gradients of the adapter and the "
                             "head summed among them before the step, the update one GPU makes",
                             "no gpus given", "as given"))
    decisions.append(Decision("order", "order", "data", "the rows in the order of the data, not shuffled",
                              "the data is written in the order to train"))
    decisions.append(Decision("optimizer", "optimizer", "adamw_torch",
                              "AdamW (PyTorch): the adapter's parameters, then the head's", REFERENCE))
    decisions.append(_decide("learning_rate", "learning rate", recipe.learning_rate, LEARNING_RATE,
                             lambda r: f"{r:g} for the adapter", REFERENCE))
    decisions.append(_decide("head_learning_rate", "head rate", recipe.head_learning_rate, HEAD_LEARNING_RATE,
                             lambda r: f"{r:g} for the head", REFERENCE))
    decisions.append(_decide("schedule", "schedule", recipe.schedule, SCHEDULE,
                             lambda s: "linear warm-up, then linear decay to 0 over the planned steps",
                             f"min(1, (s + 1) / warm-up) x (1 - s / {total}) at step s; {REFERENCE}"))
    decisions.append(_decide("warmup_steps", "warm-up", recipe.warmup_steps, warmup_auto, lambda n: f"{n} steps",
                             f"{REFERENCE} ({WARMUP_STEPS} steps), at most {m2_job.WARMUP_SHARE:.0%} of the "
                             f"{total} planned steps"))
    if group_metrics is not None:
        counts = {}
        for r in rows:
            counts[r["train_group"]] = counts.get(r["train_group"], 0) + 1
        decisions.append(Decision(
            "train_group_column", "loss by group", recipe.train_group_column,
            f"the loss of each value of {recipe.train_group_column!r} logged at each logging step beside the loss: "
            + "; ".join(f"{group} ({counts[group]:,} questions) as {metric}" for group, metric in group_metrics.items()),
            "as given", "user", None, "none"))
    decisions.append(_decide("head_only", "head only", recipe.head_only, HEAD_ONLY,
                             lambda n: f"the first {n:,} questions of the data train the head alone, the adapter "
                                       "frozen", REFERENCE))
    decisions.append(_decide("max_grad_norm", "clipping", recipe.max_grad_norm, MAX_GRAD_NORM,
                             lambda n: f"gradient norm at most {n:g}, the adapter and the head together", REFERENCE))
    decisions.append(_decide("weight_decay", "weight decay", recipe.weight_decay, WEIGHT_DECAY, lambda n: f"{n:g}",
                             REFERENCE))
    length = (f"{job.steps} steps" if job.steps is not None
              else f"{job.epochs or 1:g} epoch{'s' if (job.epochs or 1) != 1 else ''}")
    decisions.append(Decision("length", "length", total, f"{length}: {questions:,} questions, {total} steps",
                              "as given" if job.steps or job.epochs else "one epoch, as no steps were given"))

    # The trainer, built only with the model; its arguments are built either way, and say where it reports
    args = {"output_dir": output, "per_device_train_batch_size": 1, "per_device_eval_batch_size": 1,
            "gradient_accumulation_steps": 1, "max_steps": total, "learning_rate": rate,
            "weight_decay": weight_decay, "max_grad_norm": max_grad_norm, "optim": "adamw_torch", "logging_steps": 1,
            "remove_unused_columns": False, "label_names": [], "train_sampling_strategy": "sequential",
            "bf16": False, "fp16": False, "use_cpu": not cuda, "dataloader_num_workers": 0}
    if job.report_to is not None:
        args["report_to"] = list(job.report_to) if isinstance(job.report_to, tuple) else job.report_to
    every = None
    if eval_rows is not None:
        every_auto = max(1, math.ceil(total / EVALUATIONS))
        every = job.eval_every if job.eval_every is not None else every_auto
        args.update(eval_strategy="steps", eval_steps=every, prediction_loss_only=True)
    training_args = ChoiceArguments(**args)
    settings = {"rows": rows, "eval_rows": eval_rows, "head_only": head_only, "effective_batch": effective,
                "learning_rate": rate, "head_learning_rate": head_rate, "weight_decay": weight_decay,
                "warmup_steps": warmup, "config": config, "start": start, "start_step": start_step, "gpus": gpus,
                "group_metrics": group_metrics, "eval_group_metrics": eval_group_metrics,
                # Balanced by tokens until the plan has timed updates (see shares below)
                "schedule": Schedule(rows, effective, questions, gpus, per_pass, pass_tokens, BY_TOKENS)}
    trainer = None
    if chooser is not None:
        # One process trains on its one GPU: the Trainer's DataParallel would split a question
        if training_args.n_gpu > 1:
            training_args._n_gpu = 1
        trainer = ChoiceTrainer(model=chooser, args=training_args, train_dataset=Shares(total, gpus),
                                eval_dataset=(Questions(len(eval_rows), len(eval_rows), evaluation=True)
                                              if eval_rows is not None else None),
                                data_collator=one, processing_class=tokenizer, settings=settings)
    if eval_rows is not None:
        value = {"data": report["eval_source"], "rows": len(eval_rows), "every": every}
        evaluation_text = (f"{len(eval_rows):,} questions of {report['eval_source']}, every {every} steps, the loss "
                           "counted as the training's")
        if eval_group_metrics is not None:
            counts = {}
            for r in eval_rows:
                group = r.get("group") or _choice.GROUP
                counts[group] = counts.get(group, 0) + 1
            value["groups"] = eval_group_metrics
            evaluation_text += ("; the loss of each group logged too: "
                                + "; ".join(f"{group} ({counts[group]:,} questions) as {metric}"
                                            for group, metric in eval_group_metrics.items()))
        if job.eval_every is None:
            decisions.append(Decision("evaluation", "evaluation", value, evaluation_text,
                                      f"about {EVALUATIONS} evaluations over the {total} planned steps"))
        else:
            decisions.append(Decision("evaluation", "evaluation", value, evaluation_text, "", "user",
                                      {**value, "every": every_auto}, f"every {every_auto} steps"))
    else:
        decisions.append(Decision("evaluation", "evaluation", None, "none", "no eval_data given"))
    decisions.append(Decision("data", "data", report["source"],
                              f"{report['source']}: {report['decision']['text']}", f"preprocessed in {folder}"))
    decisions.append(Decision("output", "output", output, output,
                              "as given" if job.output is not None else "named after the model and the task"))
    reported = list(training_args.report_to or [])
    decisions.append(Decision("report_to", "tracking", reported, ", ".join(reported) or "none",
                              "as given" if job.report_to is not None else "Transformers' default"))
    decisions.append(Decision("allocator", "allocator", _allocator.DECISION, _allocator.DECISION))

    # The milestones, and the weights that answer them
    answering = None
    answering_method = job.milestone_weights if job.milestone_weights is not None else job.method
    if job.milestone_weights is not None and job.milestone_weights != job.method:
        if reusing is None:
            answering = (job.milestone_weights,
                         _answering_chooser(job, job.milestone_weights, attention_of(job), rank, alpha, names, kind,
                                            set_layers, none_output, per_pass, tokenizer.pad_token_id))
        decisions.append(Decision("milestone_weights", "milestone weights", job.milestone_weights,
                                  f"a second copy of the base loaded as {job.milestone_weights} answers the "
                                  "milestones' rows, the adapter and the head copied into it at each milestone",
                                  "as given: the answers of the weights the model will be served on"))
    elif job.milestones is not None and job.milestone_eval is not None:
        decisions.append(Decision("milestone_weights", "milestone weights", job.method,
                                  f"the training's own weights ({job.method}) answer the milestones' rows",
                                  "as given" if job.milestone_weights is not None else "no milestone_weights given"))
    milestone_at = milestone_rows = None
    if job.milestones is not None:
        milestone_at = [s for s in _milestones.steps(total, job.milestones, job.milestone_growth) if s > start_step]
        if job.milestone_eval is not None:
            milestone_rows, _ = _choice.read_encoded(job.milestone_eval, tokenizer, "milestone_eval", target=False,
                                                     right=True, none=none_output)

    # The time per step, and the memory: updates of the data timed (time_updates), and every planned update priced
    # at its slowest share by the coefficients fitted to them, plus the step; reusing measurements, their
    # coefficients price this data's updates
    timed = job.timed_steps if job.timed_steps is not None else TIMED_STEPS
    seconds_per_step = estimated = timing = None
    milestone_each = None
    milestone_timing = ""
    steps = milestone = memory = None
    coefficients, shares_why = BY_TOKENS, "no update timed: the shares balanced by the padded tokens they read"
    if first is not None and first.get("shares") is not None and first["shares"]["value"] is not None:
        coefficients = first["shares"]["value"]["coefficients"]
        shares_why = "the first session's, so that the resumed training shares the questions out as it did"
    passes_why = "as given" if overrides.pass_tokens is not None else "no update timed: the plan's default"
    if reusing is not None:
        steps = reusing["steps"]
        coefficients, shares_why = steps["coefficients"], f"the measurements' ({steps['how']})"
        if overrides.pass_tokens is None:
            pass_tokens, passes_why = steps["pass_tokens"], f"the measurements': {steps['passes_why']}"
        schedule = Schedule(rows, effective, questions, gpus, per_pass, pass_tokens, coefficients)
        estimated = sum(schedule.seconds(u, coefficients) + steps["step_seconds"] for u in range(start_step, total))
        seconds_per_step = estimated / (total - start_step)
        time_why = f"{steps['how']}; {_priced_text(coefficients, steps['step_seconds'], gpus)}"
        memory = reusing["memory"]
        if milestone_rows is not None and milestone_at:
            milestone = reusing.get("milestone")
            if milestone is None or milestone["weights"] != answering_method:
                raise MeasureAgain(f"the milestones' rows are answered by the {answering_method} weights, and the "
                                   "earlier plan timed no milestone with them")
            milestone_each = milestone["seconds_per_token"] * sum(map(_choice.tokens_read, milestone_rows)) / gpus
            milestone_timing = f"{milestone['how']}, priced by the tokens these rows read" + _rows_shared(gpus)
            estimated += milestone_each * len(milestone_at)
        elif reusing.get("milestone") is not None:
            milestone = reusing["milestone"]
    elif timed == 0:
        time_why = "timed_steps=0"
    elif first is not None:
        time_why = "a resumed training: the first session's timing"
    elif not cuda and job.timed_steps is None:
        time_why = "the model is not on a CUDA GPU; timed_steps set by hand times the steps there too"
    else:
        # The largest passes the GPUs' memory holds: the person's, or from PASS_TOKENS_FIRST halved until every
        # timed update fits, the one of the training's largest pass first
        tried = []
        pass_tokens = overrides.pass_tokens if overrides.pass_tokens is not None else PASS_TOKENS_FIRST
        while True:
            chooser.pass_tokens = pass_tokens
            probe = Schedule(rows, effective, questions, gpus, per_pass, pass_tokens, BY_TOKENS)
            chosen = timed_updates(probe, start_step, TIMED_UPDATES if job.timed_steps is None else timed)
            found = time_updates(trainer, probe, chosen)
            if found is not None:
                break
            tried.append(pass_tokens)
            if overrides.pass_tokens is not None or pass_tokens // 2 < PASS_TOKENS_LEAST:
                raise RuntimeError(f"passes of {pass_tokens:,} tokens did not fit the GPU's memory"
                                   + (": lower overrides.pass_tokens" if overrides.pass_tokens is not None else
                                      f", nor any of {', '.join(f'{t:,}' for t in tried)}")
                                   + (f". PyTorch: {probe.short}" if probe.short else ""))
            pass_tokens //= 2
            if cuda:
                torch.cuda.empty_cache()
        if overrides.pass_tokens is None:
            passes_why = (f"the largest of {PASS_TOKENS_FIRST:,} halved that the timed updates fit, the one of the "
                          "training's largest pass first" + (f" ({', '.join(f'{t:,}' for t in tried)} did not)"
                                                             if tried else ""))
        coefficients = found["coefficients"]
        schedule = Schedule(rows, effective, questions, gpus, per_pass, pass_tokens, coefficients)
        estimated = sum(schedule.seconds(u, coefficients) + found["step"] for u in range(start_step, total))
        seconds_per_step = estimated / (total - start_step)
        how = (f"{len(found['points'])} shares of {len(chosen)} updates of the data timed after one to warm up, the "
               f"adapter training, among them the update of the question of the most tokens read, {max(sizes):,} "
               "tokens" + (", each GPU timing its own share" if gpus > 1 else ""))
        shares_why = f"fitted to the timed shares ({how})"
        time_why = f"{how}; {_priced_text(coefficients, found['step'], gpus)}"
        timing = _sessions.Timing(seconds_per_step, None, found["peak_gpu_bytes"], found["peak_host_bytes"],
                                  found["host_holds_gpu"])
        steps = {"largest_tokens": max(sizes), "coefficients": coefficients, "step_seconds": found["step"],
                 "how": how, "pass_tokens": pass_tokens, "passes_why": passes_why}
        if milestone_rows is not None and milestone_at:
            sample = milestone_sample(milestone_rows)
            if answering is not None:
                _choice.copy_trainable(chooser, answering[1])
            began = time.perf_counter()
            # Each GPU answers the whole sample, timed alone; the rows of a milestone are shared out among them
            _choice.answer(answering[1] if answering is not None else chooser, sample)
            answered = _most([time.perf_counter() - began])[0]
            sample_tokens = sum(map(_choice.tokens_read, sample))
            milestone_each = answered * sum(map(_choice.tokens_read, milestone_rows)) / sample_tokens / gpus
            milestone_timing = (f"timed on {len(sample)} of the {len(milestone_rows):,} rows, spread over them, and "
                                "scaled by the tokens they read" if len(sample) < len(milestone_rows)
                                else f"timed on its {len(milestone_rows)} rows") + _rows_shared(gpus)
            milestone = {"weights": answering_method, "seconds_per_token": answered / sample_tokens,
                         "how": f"timed on {len(sample)} rows of {sample_tokens:,} tokens"}
            estimated += milestone_each * len(milestone_at)
    if trainer is not None:
        trainer.settings["schedule"] = Schedule(rows, effective, questions, gpus, per_pass, pass_tokens, coefficients)
    decisions.append(Decision(
        "pass_tokens", "pass tokens", pass_tokens,
        f"at most {pass_tokens:,} tokens a forward pass holds: a GPU's questions of an update read together as fit, "
        "their shared texts in one pass and then their candidates, each question's shared text once a pass; a "
        "longer question alone", passes_why, "user" if overrides.pass_tokens is not None else "auto"))
    decisions.append(Decision(
        "shares", "shares", {"coefficients": coefficients},
        ("one GPU reads every question of an update" if gpus == 1 else
         f"each update's {effective} questions shared out among the {gpus} GPUs by their cost alone, the costliest "
         "first, each to the GPU with the least so far: the step waits for the slowest share, and the update is the "
         "same whichever GPU reads which question"), shares_why))
    if job.milestones is not None:
        what = f"the adapter and the head saved apart in {output}/{_milestones.FOLDER}/step-<N>"
        if milestone_rows is not None:
            groups = sorted({row.get("group") or _choice.GROUP for row in milestone_rows})
            what += (f", and {len(milestone_rows):,} rows answered by their top candidate, the right ones counted "
                     f"({', '.join(groups)})")
            if milestone_each is not None:
                what += f"; each about {_sessions.duration_text(milestone_each)} ({milestone_timing})"
        decisions.append(Decision("milestones", "milestones", {"steps": milestone_at, "seconds": milestone_each},
                                  f"{len(milestone_at)} at steps "
                                  f"{_steps_text(milestone_at, job.milestone_growth is not None)}: {what}",
                                  _milestones.spacing_text(total, job.milestones, job.milestone_growth)))
    else:
        decisions.append(Decision("milestones", "milestones", None, "none", "no milestones given"))
    # An evaluation reads each of its rows once without gradients, as a milestone answers its rows: priced on the
    # milestones' timing when the training's own weights answer them
    if eval_rows is not None:
        priced = milestone is not None and milestone["weights"] == job.method
        evaluation = next(d for d in decisions if d.name == "evaluation")
        count = len(range(every, total + 1, every))
        if priced:
            each_evaluation = milestone["seconds_per_token"] * sum(map(_choice.tokens_read, eval_rows)) / gpus
            evaluation.value = {**evaluation.value, "seconds": each_evaluation, "count": count}
            evaluation.text += (f"; each about {_sessions.duration_text(each_evaluation)}, {count} of them about "
                                f"{_sessions.duration_text(each_evaluation * count)}, priced as the milestones' "
                                f"answers by the tokens its rows read" + _rows_shared(gpus))
        else:
            evaluation.text += ("; its time not priced: no milestone answered by the training's weights was timed")
    duration = "not timed"
    milestone_seconds = milestone_each * len(milestone_at) if milestone_each is not None and milestone_at else 0.0
    if seconds_per_step is not None:
        duration = _sessions.time_line(seconds_per_step, estimated, total - start_step,
                                       milestones=len(milestone_at or []), milestone_seconds=milestone_seconds,
                                       evaluations_counted=False)
    decisions.append(Decision("duration", "time", seconds_per_step, duration, time_why))
    peak_gpu = peak_host = request = None
    memory_why = ("the GPU: the most PyTorch reserved over the timed steps on the question of the most tokens read; "
                  "the host: the process's peak resident memory, loading included")
    if timing is not None:
        request, request_why = _sessions.memory_request(timing)
        if gpus > 1:
            request, request_why = request * gpus, f"{request_why}, for each of the {gpus} processes"
        memory = {"peak_gpu_bytes": timing.peak_gpu_bytes, "peak_host_bytes": timing.peak_host_bytes,
                  "request": request, "why": request_why}
    if memory is None:
        decisions.append(Decision("memory", "memory", None, "not measured",
                                  f"measured over the timed steps, and none ran: {time_why}"))
    else:
        peak_gpu, peak_host, request = memory["peak_gpu_bytes"], memory["peak_host_bytes"], memory["request"]
        decisions.append(Decision("memory", "memory", {"peak_gpu_bytes": peak_gpu, "peak_host_bytes": peak_host,
                                                       "memory_request_bytes": request},
                                  (f"peak {_gib(peak_gpu)} on {'each' if gpus > 1 else 'the'} GPU, "
                                   if peak_gpu is not None else "")
                                  + f"{_gib(peak_host)} on the host{' for each process' if gpus > 1 else ''}; a job should ask for {request // 2**30} GiB "
                                    f"({memory['why']})", memory_why))

    # What was measured, kept for a later plan to reuse; or what this one reused
    if reusing is not None:
        device_name, free_bytes = reusing["device"], reusing["free_bytes"]
        reused = "the time of a step, the memory" + (" and a milestone's time" if milestone_each is not None else "")
        decisions.append(_reused_decision(
            reusing, reused_from, reused,
            "nothing they depend on changed (the model, the method, the attention, the LoRA rank and targets, the "
            f"head and the candidates per pass), and the data's longest question reads {max(sizes):,} tokens, at "
            f"most the {steps['largest_tokens']:,} measured"))
        measurements = {**reusing, "from": reusing.get("from") or reused_from or None, "milestone": milestone}
    else:
        device_name = torch.cuda.get_device_name(device) if cuda else "the CPU"
        free_bytes = torch.cuda.mem_get_info(device)[0] if cuda else None
        measurements = None
        if timing is not None and first is None:
            measurements = {"key": measured_key(job), "device": device_name, "free_bytes": free_bytes,
                            "facts": {"decisions": [d.to_dict() for d in decisions if d.name in MODEL_DECISIONS],
                                      "targets": target_count, "cuda": cuda},
                            "steps": steps, "memory": memory, "milestone": milestone}
    seconds = estimated
    if first is not None:
        decisions = [Decision(**first[d.name]) if d.name in RESUMED and d.name in first else d for d in decisions]
        free_bytes, seconds_per_step, seconds = (job._first["free_bytes"], job._first["seconds_per_step"],
                                                 job._first["estimated_seconds"])
        peak_gpu, peak_host, request = (job._first["peak_gpu_bytes"], job._first["peak_host_bytes"],
                                        job._first["memory_request_bytes"])
    plan = Plan(model=model_name, task=job.task, method=job.method, device=device_name, free_bytes=free_bytes,
                decisions=_ordered(decisions), seconds_per_step=seconds_per_step, estimated_seconds=seconds,
                peak_gpu_bytes=peak_gpu, peak_host_bytes=peak_host, memory_request_bytes=request,
                measurements=measurements)
    prepared = _Prepared(chooser, tokenizer, trainer, plan, output, milestones=milestone_at,
                         milestone_rows=milestone_rows)
    prepared.choice = {"config": config, "earlier": start["milestones"] if start is not None else [],
                       "answering": answering}
    return prepared
