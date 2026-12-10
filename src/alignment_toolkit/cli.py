"""Configuration inspection and TRL training CLI."""

from __future__ import annotations

import argparse
import json
import sys
import os
from pathlib import Path
from .lang import english_terminal

from .config import load_experiment


class _LineProgressStream:
    """Turn tqdm's carriage-return refreshes into lines the Hub can stream."""

    def __init__(self, stream):
        self.stream = stream

    def write(self, value):
        return self.stream.write(value.replace("\r\n", "\n").replace("\r", "\n"))

    def flush(self):
        self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


@english_terminal
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="alignment")
    commands=parser.add_subparsers(dest='command',required=True)
    for name in ('resolve','dry-run','train','evaluate'):
        command=commands.add_parser(name)
        command.add_argument('--config',required=True)
        if name=='evaluate':
            command.add_argument('--model',help='Optional evaluation model override')
            command.add_argument('--profile',help='Evaluation profile')
            command.add_argument('--max-samples',type=int)
    args = parser.parse_args(argv)
    spec = load_experiment(args.config)
    if args.command == "train":
        ids=spec.raw.get('gpus',[])
        if ids:os.environ['CUDA_VISIBLE_DEVICES']=','.join(map(str,ids))
        original_stderr=sys.stderr
        sys.stderr = _LineProgressStream(sys.stderr)
        from .pipeline import AlignmentExperiment
        from .trl_runner import TRLRunner

        try:
            result = AlignmentExperiment(spec, runner=TRLRunner()).run()
        finally:
            sys.stderr=original_stderr
        if os.environ.get('ALIGNMENT_RESULT_FILE'):
            Path(os.environ['ALIGNMENT_RESULT_FILE']).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        print('Training complete')
        for stage in result['stages']:
            print('Model artifacts: ' + stage['model_path'])
        return 0
    if args.command == "evaluate":
        from .evaluation import load_evaluation_profile, resolve_evaluation_model, run_safety_evaluation

        profile = load_evaluation_profile(args.config, args.profile)
        model_name_or_path, model_kwargs = resolve_evaluation_model(spec, args.config, args.model)
        output_root = spec.output.get("root", "outputs")
        output_dir = f"{output_root}/{spec.name}/evaluation/{profile['name']}"
        result = run_safety_evaluation(
            model_name_or_path=model_name_or_path,
            profile=profile,
            output_dir=output_dir,
            max_samples=args.max_samples,
            model_kwargs=model_kwargs,
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    print(json.dumps(spec.raw, indent=2, ensure_ascii=False))
    if args.command == "dry-run":
        print(f"dry-run ok: {len(spec.stages)} stage(s)")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
