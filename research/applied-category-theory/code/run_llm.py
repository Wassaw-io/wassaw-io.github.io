"""Loads the model once and runs every language-model experiment.  About an hour on a laptop CPU."""
import importlib, pathlib, sys, time, traceback
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from local_llm import LLM

def load(path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(path.parent.name.replace("-", "_"), path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

if __name__ == "__main__":
    llm = LLM(); site = HERE.parents[2]
    work = {d: site / "work" / d / "experiment.py" for d in ("sql-checker", "invoice-extraction")}
    names = sys.argv[1:] or ["policy_gaps", "sql-checker", "missing_arguments", "renaming", "fact_order", "invoice-extraction"]
    jobs = [(n, (lambda n=n: load(work[n]).main(llm)) if n in work else (lambda n=n: importlib.import_module("exp_" + n).run(llm))) for n in names]
    for name, job in jobs:
        t = time.time()
        try: job()
        except Exception: traceback.print_exc()
        print(f"-- {name}: {time.time() - t:.0f} s", flush=True)
