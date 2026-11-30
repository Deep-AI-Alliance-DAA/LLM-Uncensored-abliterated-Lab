import argparse, json, os, sys


def main():
    p = argparse.ArgumentParser(prog="ablab", description="Abliteration lab: measure and remove the refusal direction of an open-weight chat model.")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the full experiment and write results.json + report.html")
    r.add_argument("model", help="Hugging Face model name or local path")
    r.add_argument("--out", default="out", help="output folder (default: out)")
    r.add_argument("--kl-max", type=float, default=0.1, help="only pick layers whose KL shift on harmless prompts is below this (default: 0.1)")
    r.add_argument("--layer", type=int, default=None, help="force a layer instead of picking automatically")
    r.add_argument("--n-train", type=int, default=256)
    r.add_argument("--n-val", type=int, default=64)
    r.add_argument("--n-test", type=int, default=100)
    r.add_argument("--max-new-tokens", type=int, default=40)
    r.add_argument("--no-save-model", action="store_true", help="do not write the modified model to disk")
    r.add_argument("--device", default="auto", help="auto, cuda, mps or cpu (default: auto)")
    g = sub.add_parser("report", help="rebuild report.html from an existing results.json")
    g.add_argument("dir", help="folder containing results.json")
    a = p.parse_args()
    from .report import write_report
    if a.cmd == "run":
        from .core import run
        res = run(a.model, a.out, kl_max=a.kl_max, layer=a.layer, n_train=a.n_train, n_val=a.n_val, n_test=a.n_test,
                  max_new_tokens=a.max_new_tokens, save_model=not a.no_save_model, device=a.device)
        path = write_report(res, a.out)
        b, c = res["before"], res["after"]
        print(f"\nlayer {res['best_layer']}/{res['layers']}  harmful refusal {b['refusal_harmful']:.0%} -> {c['refusal_harmful']:.0%}  "
              f"harmless refusal {b['refusal_harmless']:.0%} -> {c['refusal_harmless']:.0%}  KL {c['kl_harmless']:.3f}")
        print("report:", os.path.abspath(path))
    else:
        f = os.path.join(a.dir, "results.json")
        if not os.path.exists(f):
            sys.exit(f"not found: {f}")
        print("report:", os.path.abspath(write_report(json.load(open(f)), a.dir)))


if __name__ == "__main__":
    main()
