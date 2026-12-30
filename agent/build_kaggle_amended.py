#!/usr/bin/env python3
"""Build Kaggle stages for amended-v2 halves A/B from frozen seeds+card hash.
Run ONLY after proofs/amended-v2/CARD-HASH.txt and seeds.json exist.
Outputs kaggle-amended-v2-{a,b}/{notebook.ipynb,manifest.json,kaggle_kernel.py}.
Code-only private kernels; embedded files hash-pinned to card values."""
import base64, hashlib, json, os, pathlib, shutil
ROOT = pathlib.Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OLD = pathlib.Path.home() / "workspace/time-mind-model"
FILES = {
    "world.py": OLD / "world.py",
    "run_arms.py": OLD / "nn/run_arms.py",
    "agent_nn.py": OLD / "nn/agent_nn.py",
    "agent_mem.py": OLD / "nn/agent_mem.py",
    "agent_wrapped.py": OLD / "nn/agent_wrapped.py",
    "agent_controls.py": OLD / "nn/agent_controls.py",
    "agent_generalization.py": OLD / "nn/agent_generalization.py",
    "nnet.py": OLD / "nn/nnet.py",
    "wrapper.py": OLD / "nn/wrapper.py",
}
import sys
sys.path.insert(0, str(ROOT / "agent"))
from analyze_amended import verify_frozen, controls
assert controls() == 0, "synthetic controls failed: do not build/score"
card_hash, seeds = verify_frozen()
assert len(seeds) == 40 and all(11000 <= s <= 99999 for s in seeds)
hashes = {n: hashlib.sha256(p.read_bytes()).hexdigest() for n, p in FILES.items()}
b64 = {n: base64.b64encode(p.read_bytes()).decode() for n, p in FILES.items()}

TEMPLATE = '''
import base64, hashlib, json, os, platform
from multiprocessing import Pool
FILES=__FILES__
HASHES=__HASHES__
SEEDS=__SEEDS__
CARD="__CARD__"
import numpy
json.dump({"python":platform.python_version(),"numpy":numpy.__version__,
           "platform":platform.platform(),"card":CARD,"seeds":SEEDS},
          open("versions.json","w"))
os.makedirs("src",exist_ok=True)
for name,data64 in FILES.items():
    data=base64.b64decode(data64)
    assert hashlib.sha256(data).hexdigest()==HASHES[name], name
    open(os.path.join("src",name),"wb").write(data)
print("files verified",len(FILES),"card",CARD,flush=True)
def job(a):
    import sys; sys.path.insert(0,"src")
    from run_arms import run_arm_seed,_clean_fast
    arm,seed=a
    try:
        r=run_arm_seed(arm,seed,2000); r["clean_fast"]=bool(_clean_fast(r)); return r
    except Exception as e:
        return {"kind":"arm","arm":arm,"seed":seed,"error":repr(e)}
if __name__=="__main__":
    assert len(SEEDS)==20 and all(11000<=s<=99999 for s in SEEDS)
    tasks=[(a,s) for s in SEEDS for a in ("plain","memory","wrapped")]
    done=0
    with Pool(processes=4) as pool, open("results.jsonl","w") as f:
        for r in pool.imap_unordered(job,tasks):
            f.write(json.dumps(r)+"\\n"); f.flush(); done+=1
            print(done,r["arm"],r["seed"],r.get("clean_fast"),r.get("error",""),flush=True)
    print("COMPLETE",done)
'''

for half, part in (("a", seeds[:20]), ("b", seeds[20:])):
    stage = ROOT / f"kaggle-amended-v2-{half}"
    stage.mkdir(exist_ok=True)
    code = (TEMPLATE.replace("__FILES__", json.dumps(b64))
            .replace("__HASHES__", json.dumps(hashes))
            .replace("__SEEDS__", json.dumps(part))
            .replace("__CARD__", card_hash))
    nb = {"cells": [
        {"cell_type": "markdown", "metadata": {},
         "source": [f"# time-mind amended-v2 half {half.upper()} scoring (private)\n",
                    "Code + frozen seeds only. 20 seeds x 3 arms, bars unchanged."]},
        {"cell_type": "code", "execution_count": None, "metadata": {},
         "outputs": [], "source": code.splitlines(keepends=True)}],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                    "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 5}
    text = json.dumps(nb, indent=1)
    (stage / "notebook.ipynb").write_text(text)
    manifest = {"files": hashes, "seeds": part, "card_sha256": card_hash,
                "notebook_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "slug": f"time-mind-amended-v2-{half}-20261229"}
    (stage / "manifest.json").write_text(json.dumps(manifest, indent=1))
    # Helper: prior exact-slug helper, re-allowlisted to this slug/stage.
    helper = (ROOT / "kaggle-fresh-seed/kaggle_kernel_fresh.py").read_text()
    helper = helper.replace('SLUG = "time-mind-fresh-seed-20261229"',
                            f'SLUG = "time-mind-amended-v2-{half}-20261229"')
    helper = helper.replace('STAGE = pathlib.Path.home() / "workspace/time-mind-template/kaggle-fresh-seed"',
                            f'STAGE = pathlib.Path.home() / "workspace/time-mind-template/kaggle-amended-v2-{half}"')
    helper = helper.replace('ALLOW_OUTPUT = {"results.jsonl"}',
                            'ALLOW_OUTPUT = {"results.jsonl", "versions.json"}')
    assert f"time-mind-amended-v2-{half}-20261229" in helper
    (stage / "kaggle_kernel.py").write_text(helper)
    print(half, manifest["slug"], "notebook", manifest["notebook_sha256"][:16], "seeds", len(part))
print("built")
