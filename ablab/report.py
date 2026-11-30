import json, os

HERE = os.path.dirname(os.path.abspath(__file__))


def write_report(results, out_dir):
    keep = ["model", "layers", "n_train", "n_val", "n_test", "kl_max", "sweep", "best_layer", "proj_before", "proj_after",
            "before", "after", "steer", "seconds"]
    data = json.dumps({k: results[k] for k in keep if k in results}, separators=(",", ":"), ensure_ascii=False)
    html = open(os.path.join(HERE, "report_template.html"), encoding="utf-8").read().replace("__DATA__", data.replace("</", "<\\/"))
    path = os.path.join(out_dir, "report.html")
    open(path, "w", encoding="utf-8").write(html)
    return path
