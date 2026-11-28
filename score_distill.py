"""Score a model on the 282 hard distillation targets (not the held-out benchmark).

Generate answers first with molab_hadron_bench.py's "Distillation targets" task set, then:

  uv run --with huggingface_hub python score_distill.py \
      Mellum2.1-12B-A2.5B-Thinking-32k Hadron-Mellum2.1-12B-A2.5B-sft2-32k

This runs the same sandbox.verify as eval.py. Reports go to eval/<TAG>/distill.jsonl and .txt, and upload to
hadron-data unless --no-upload is given. --answers-file is a local answer JSON for a dry run.
"""
import argparse
import json
import os
import tempfile

from hadron_score import score_task, summarize

DATASET = "neutronai-code/hadron-data"
TARGETS = "distill_targets_Mellum2.1-12B-A2.5B-Thinking-32k.jsonl"
BASELINE = "Mellum2.1-12B-A2.5B-Thinking-32k"


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tags", nargs="*", default=[BASELINE], help="model tags under gen/ (default: the base)")
    ap.add_argument("--answers-file", default="", help="local answer JSON instead of downloading gen/<tag>/train/distill-000.json")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="score only the first N targets (0 = all; for debugging)")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--no-upload", action="store_true")
    ap.add_argument("--report", default="", help="write the JSONL report here instead of eval/<tag>/distill.jsonl")
    args = ap.parse_args()

    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    targets = {t["id"]: t for t in read_jsonl(TARGETS)}
    with open("distill_skip_ids.json", encoding="utf-8") as f:
        skip_ids = set(json.load(f))
    tasks = {tid: t for tid, t in targets.items() if tid not in skip_ids}
    tasks = dict(list(tasks.items())[: args.limit or None])
    print(f"{len(tasks)} distillation targets ({len(skip_ids)} reviewed skips excluded)")
    cache = tempfile.mkdtemp(prefix="score_distill_")
    files = api.list_repo_files(DATASET, repo_type="dataset") if not args.answers_file else []

    for tag in args.tags:
        gen_path = f"gen/{tag}/train/distill-000.json"
        report_path = args.report or f"eval/{tag}/distill.jsonl"
        if os.path.exists(report_path) and not args.redo:
            print(f"{tag}: already scored ({report_path}); --redo to score again")
            continue
        if args.answers_file:
            with open(args.answers_file, encoding="utf-8") as f:
                gen = json.load(f)
        else:
            if gen_path not in files:
                print(f"{tag}: no answers yet ({gen_path})")
                continue
            with open(hf_hub_download(DATASET, gen_path, repo_type="dataset", local_dir=cache,
                                      force_download=True), encoding="utf-8") as f:
                gen = json.load(f)
        if not gen.get("complete"):
            print(f"{tag}: answers are not complete yet ({len(gen.get('answers', {}))} tasks)")
            continue
        gen.setdefault("model", tag)
        gen.setdefault("step", 0)
        gen.setdefault("rev", "local")
        gen.setdefault("ctx", 32768)
        gen.setdefault("n", 4)
        gen.setdefault("temperature", 0.6)
        missing = [tid for tid in tasks if tid not in gen["answers"]]
        if missing:
            raise RuntimeError(f"{tag}: missing answers for {len(missing)} targets, e.g. {missing[:3]}")
        rows = [score_task(t, gen["answers"][tid]) for tid, t in tasks.items()]
        text = summarize(tag, "distill", gen, rows)
        print(text)
        os.makedirs(os.path.dirname(report_path) or ".", exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        with open(os.path.splitext(report_path)[0] + ".txt", "w", encoding="utf-8") as f:
            f.write(text)
        if not args.no_upload:
            with open(report_path, "rb") as f:
                api.upload_file(path_or_fileobj=f.read(), path_in_repo=report_path,
                                repo_id=DATASET, repo_type="dataset", commit_message=f"{tag}: scored distillation targets")
            api.upload_file(path_or_fileobj=text.encode("utf-8"), path_in_repo=os.path.splitext(report_path)[0] + ".txt",
                            repo_id=DATASET, repo_type="dataset", commit_message=f"{tag}: distillation summary")
        print(f"wrote {report_path}")


if __name__ == "__main__":
    main()
