# Copyright Alejandro Martínez Corriá and the Thinkube contributors
# SPDX-License-Identifier: Apache-2.0

"""The meepsquared command: `meepsquared train job.yaml`, also `python -m meepsquared train job.yaml`.

    meepsquared train job.yaml               prints the plan, trains, and saves the adapter in the job's output folder
    meepsquared train job.yaml --plan-only   prints the plan and stops; nothing is trained
    meepsquared score FOLDER DATA --output OUT
                                        answers DATA's questions with the choice model saved in FOLDER and
                                        writes answers.jsonl and scores.json in OUT (see meepsquared.chooser)
    --json                              prints the plan and the result as JSON, for a platform to read
    --status-file STATUS.json           writes the training's state there as it goes (see meepsquared._sessions)
    --losses-file LOSSES.jsonl          appends each logged loss and evaluation loss there, a line of JSON each
    --stop-file STOP                    when this file exists, stops at the end of the step with a checkpoint
    --resume                            continues from the latest checkpoint in the job's output folder

A SIGTERM stops the training as the stop file does. The exit code: 0, the
training completed; 75, it stopped when asked and saved a checkpoint to
resume from; any other, it failed (the status file says why).

The YAML file holds the fields of a TrainingJob (see meepsquared.job). Relative
paths in it (data, reward files) are read from the current directory.
"""

import argparse
import json
import sys
import time
import traceback
from typing import Optional

# EX_TEMPFAIL of sysexits.h: stopped, to be continued
PAUSED = 75


def parser() -> argparse.ArgumentParser:
    command = argparse.ArgumentParser(prog="meepsquared", description="Fast LoRA and QLoRA fine-tuning")
    commands = command.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="plan and run a training job written as YAML")
    train.add_argument("job", help="the job's YAML file")
    train.add_argument("--plan-only", action="store_true", help="print the plan and stop; nothing is trained")
    train.add_argument("--json", action="store_true", help="print the plan and the result as JSON")
    train.add_argument("--status-file", help="a JSON file of the training's state, written as it goes")
    train.add_argument("--losses-file", help="a file each logged loss and evaluation loss is appended to, a line of "
                                             "JSON each; needs --status-file")
    train.add_argument("--stop-file", help="when this file exists, stop at the end of the step with a checkpoint "
                                           "(exit code 75)")
    train.add_argument("--merged", help="when the training completes, also save the base model with the adapter "
                                        "merged into 16-bit weights in this folder, from the model in memory")
    train.add_argument("--resume", action="store_true",
                       help="continue from the latest checkpoint in the job's output folder")
    preprocess = commands.add_parser("preprocess", help="tokenize, check and cut an SFT job's data once, into a "
                                                        "folder keyed by what made it; nothing is trained")
    preprocess.add_argument("job", help="the job's YAML file")
    preprocess.add_argument("--cache", required=True, help="the folder the preprocessed data is kept in, under "
                                                          "its key; found there when made before from the same inputs")
    preprocess.add_argument("--json", action="store_true", help="print the outcome as JSON: folder, key, found, "
                                                                "report")
    score = commands.add_parser("score", help="answer a file of choice questions with a trained choice model and "
                                              "count the right answers, by group")
    score.add_argument("folder", help="the folder a choice training saved, or one of its milestones")
    score.add_argument("data", help="a .jsonl or .parquet file of questions, each with its right candidates")
    score.add_argument("--output", required=True, help="the folder answers.jsonl and scores.json are written to")
    score.add_argument("--model", help="the base model's path or id, when not the one the training named")
    score.add_argument("--json", action="store_true", help="print the scores as JSON")
    return command


def main(argv: Optional[list] = None) -> int:
    command = parser()
    args = command.parse_args(argv)
    if args.command == "preprocess":
        return _preprocess(args)
    if args.command == "score":
        return _score(args)
    if args.plan_only and (args.status_file or args.stop_file or args.resume or args.losses_file or args.merged):
        command.error("--plan-only trains nothing; --status-file, --losses-file, --stop-file, --resume and --merged "
                      "are for a training")
    if args.losses_file and not args.status_file:
        command.error("--losses-file needs --status-file: the losses are written with the training's status")
    try:
        return _train(args)
    except Exception as error:
        if args.status_file is not None:
            from meepsquared import _sessions

            if _sessions.main_process():
                _sessions.mark_failed(args.status_file, error)
        traceback.print_exc()
        return 1


def _preprocess(args) -> int:
    from meepsquared.job import TrainingJob

    outcome = TrainingJob.from_yaml(args.job).preprocess(args.cache)
    if args.json:
        print(json.dumps(outcome.to_dict()), flush=True)
    return 0


def _score(args) -> int:
    from meepsquared.chooser import MeepChooser, progress_text

    chooser = MeepChooser.from_pretrained(args.folder, model=args.model)
    began = time.time()

    def progress(done, counts):
        # Every 100 rows, the share right so far, overall and by group; on stderr, so --json's stdout stays one line
        if done % 100 == 0:
            print(f"meepsquared: {done} answered, {time.time() - began:.0f} s; right so far: "
                  f"{progress_text(counts)}", file=sys.stderr, flush=True)

    scores = chooser.score(args.data, args.output, progress)
    if args.json:
        print(json.dumps(scores), flush=True)
    else:
        right = sum(s["right"] for s in scores.values())
        total = sum(s["of"] for s in scores.values())
        for group, s in scores.items():
            print(f"{group}: {s['right']} of {s['of']} right ({s['right'] / s['of']:.1%})")
        print(f"meepsquared: {right} of {total} right ({right / total:.1%}); answers in {args.output}", flush=True)
    return 0


def _train(args) -> int:
    from meepsquared import _sessions
    from meepsquared.job import TrainingJob

    if args.status_file is not None and _sessions.main_process():
        _sessions.Status(args.status_file).update()
    job = TrainingJob.from_yaml(args.job)
    # In a launch of several processes each makes the plan, and the first one prints it
    if args.plan_only:
        plan = job.plan()
        if _sessions.main_process():
            print(json.dumps(plan.to_dict(), indent=2) if args.json else plan, flush=True)
        return 0
    if args.json:
        plan = job.plan()
        if _sessions.main_process():
            print(json.dumps({"plan": plan.to_dict()}), flush=True)
    result = job.train(resume=args.resume, stop_file=args.stop_file, status_file=args.status_file,
                       stop_on_sigterm=True, losses_file=args.losses_file)
    if not result.paused:
        result.save(result.output)
        if args.merged:
            result.save(args.merged, merged=True)
    if not _sessions.main_process():
        return PAUSED if result.paused else 0
    if args.json:
        print(json.dumps({"result": result.to_dict()}), flush=True)
    elif result.paused:
        print(f"meepsquared: stopped after step {result.steps} in {result.seconds:.0f} s; checkpoint in "
              f"{result.checkpoint}; continue with --resume", flush=True)
    else:
        loss = f"{result.final_loss:.4f}" if result.final_loss is not None else "none logged"
        print(f"meepsquared: trained {result.steps} steps in {result.seconds:.0f} s, final loss {loss}; "
              f"{'model' if job.method == 'full' else 'adapter'} saved in {result.output}" + (f", merged model in {args.merged}" if args.merged else ""),
              flush=True)
    return PAUSED if result.paused else 0


if __name__ == "__main__":
    sys.exit(main())
