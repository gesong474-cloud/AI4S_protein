"""Lock the formal GFP protocol, run three evolution rounds, and publish offline reports."""

import argparse
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from evolution import make_protocol, run_evolution
from evolution_files import exclusive, load_json
from evolution_report import report
from llm_client import APIClient, LLMConfig
from run_agent import DATA_FILES, load_allowed_inputs


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, help="New experiment directory or a locked directory with --resume")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--report-only", type=Path, help="Regenerate reports from already disclosed measurements")
    args = parser.parse_args()
    root = args.root.resolve()
    try:
        if args.report_only:
            if args.output or args.resume:
                parser.error("--report-only is a separate offline operation")
            output = args.report_only.resolve()
            with exclusive(output / ".evolution.lock"):
                result = report(output)
        else:
            if args.resume and args.output is None:
                parser.error("--resume requires --output")
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            default = root / "results" / "evolution" / f"{stamp}-deepseek-seed42"
            output = (args.output or default).resolve()
            path = output / "experiment_protocol.json"
            if path.exists() != args.resume:
                parser.error("Existing experiments require --resume and new experiments require a new directory")
            if not args.resume and git(root, "status", "--porcelain", "--", "src", "prompts", "knowledge", "requirements.txt", *DATA_FILES):
                raise ValueError("Commit the experiment source and locked inputs before a formal run")
            commit = load_json(path)["code_commit"] if args.resume else git(root, "rev-parse", "HEAD")
            load_dotenv(root / ".env", override=False)
            client = APIClient(LLMConfig.from_environment())
            if client.model != "deepseek-flash":
                raise ValueError("The formal benchmark requires the configured deepseek-flash model")
            history, pool, predictor, reference, cutoff = load_allowed_inputs(root)
            if cutoff != 2.5:
                raise ValueError("GFP assay reference cutoff differs from the fixed protocol threshold")
            protocol = make_protocol(history, root, client, 42, 3, 20, commit)
            run_evolution(root, output, history, pool, predictor, reference, client, protocol)
            with exclusive(output / ".evolution.lock"):
                result = report(output)
        print(f"Completed {result['charged_experiments']} virtual experiments in {output}")
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Evolution stopped: {error}\n")


if __name__ == "__main__":
    main()
