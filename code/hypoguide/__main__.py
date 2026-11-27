import argparse
from pathlib import Path
from .util import ROOT, read, write, digest, sha, source_hashes


def main():
    parser = argparse.ArgumentParser(description="Frozen Qwen + learned prefix guidance, Causal first")
    sub = parser.add_subparsers(dest="command",required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--train",type=int,default=12)
    p.add_argument("--dev",type=int,default=4)
    p.add_argument("--test",type=int,default=8)
    p.add_argument("--upgrade",action="store_true",help="Archive engineering pilot v1 and prepare support-disjoint v2")
    p = sub.add_parser("run")
    p.add_argument("--name",required=True)
    p.add_argument("--split",choices=["train","dev","test"],required=True)
    p.add_argument("--budget",type=int)
    p.add_argument("--query-multiplier",type=float)
    p.add_argument("--limit",type=int)
    p.add_argument("--strength",type=float,default=0)
    p.add_argument("--checkpoint")
    p.add_argument("--proposal",choices=["llm","uniform"],default="llm")
    p.add_argument("--mode",choices=["step","native"],default="step")
    p.add_argument("--seed",type=int,default=430081)
    p = sub.add_parser("train")
    p.add_argument("--name",required=True)
    p.add_argument("--train-run",required=True)
    p.add_argument("--dev-run",required=True)
    p.add_argument("--epochs",type=int,default=12)
    p.add_argument("--batch-size",type=int,default=64)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p = sub.add_parser("score")
    p.add_argument("run_directory")
    p = sub.add_parser("freeze")
    p.add_argument("--development-run",required=True)
    args=vars(parser.parse_args())
    command=args.pop("command")
    if command == "prepare":
        from .prepare import prepare
        prepare(**args)
    elif command == "run":
        from .experiment import run
        run(**args)
    elif command == "train":
        from .training import train
        train(**args)
    elif command == "score":
        from .experiment import score
        score(args["run_directory"])
    else:
        path=ROOT/"freeze.json"
        if path.exists():
            raise ValueError("Test protocol already frozen")
        folder=Path(args["development_run"])
        config=read(folder/"config.json")
        summary=read(folder/"summary.json")
        if config["split"] != "dev" or not config["strength"] or not summary["complete"]:
            raise ValueError("Select a completed guided DEVELOPMENT run before testing")
        if config["source_hashes"] != source_hashes():
            raise ValueError("Source changed after development; rerun with frozen code")
        selected={k:config[k] for k in ("strength","checkpoint_sha256","seed","proposal","mode","epsilon","budget","query_multiplier")}
        baseline={**selected,"strength":0.0,"checkpoint_sha256":None}
        uniform={**baseline,"proposal":"uniform"}
        uniform_guided={**selected,"proposal":"uniform"}
        native={**baseline,"mode":"native"}
        write(path,{"selected":selected,"allowed_variants":[selected,baseline,uniform,uniform_guided,native],
                    "source_hashes":source_hashes(),"data_sha256":digest(read(ROOT/"data/manifest.json")),
                    "development_config_sha256":sha(folder/"config.json"),"development_summary_sha256":sha(folder/"summary.json")})
        print("Frozen test protocol; no test generated")


if __name__ == "__main__":
    main()
