"""Run every task's oracle solution and grader outside Docker, plus three adversarial submissions."""
import json, os, subprocess, sys, tempfile, collections
from pathlib import Path
from multiprocessing import Pool

ROOT = Path(sys.argv[1])
PY = sys.executable


def grade(task, answer_obj):
    with tempfile.TemporaryDirectory() as d:
        a = Path(d) / "answer.json"
        if answer_obj is not None:
            a.write_text(json.dumps(answer_obj))
        subprocess.run([PY, task / "tests/grade.py", a, task / "tests/expected.json", d], check=True, capture_output=True)
        return float((Path(d) / "reward.txt").read_text())


def perturb(ans):
    out = {}
    for k, v in ans.items():
        if isinstance(v, bool): out[k] = not v
        elif isinstance(v, (int, float)): out[k] = v * 1.3 + 0.1
        elif isinstance(v, list): out[k] = [x + 1.0 for x in v]
        else: out[k] = "wrong"
    return out


def one(task):
    with tempfile.TemporaryDirectory() as d:
        env = dict(os.environ, GAIA_DATA_DIR=str(task / "environment/data"), GAIA_ANSWER=f"{d}/answer.json")
        r = subprocess.run([PY, task / "solution/solve.py"], env=env, capture_output=True, text=True)
        if r.returncode:
            return task.name, None, r.stderr[-300:]
        ans = json.loads(Path(f"{d}/answer.json").read_text())
    return task.name, dict(oracle=grade(task, ans), empty=grade(task, None), perturbed=grade(task, perturb(ans)),
                           keys_only={k: grade(task, {kk: ans[kk] for kk in ans if kk != k}) for k in list(ans)[:1]}), None


if __name__ == "__main__":
    tasks = sorted(p for p in ROOT.iterdir() if (p / "task.toml").exists())
    with Pool() as pool:
        res = pool.map(one, tasks, chunksize=8)
    fam = collections.defaultdict(lambda: collections.defaultdict(list))
    fails = []
    for name, r, err in res:
        f = name.rsplit("-", 1)[0]
        if r is None:
            fails.append((name, err)); continue
        for k in ("oracle", "empty", "perturbed"):
            fam[f][k].append(r[k])
        if r["oracle"] < 1:
            fails.append((name, f"oracle reward {r['oracle']}"))
    for f, d in fam.items():
        print(f"{f:28s} n={len(d['oracle'])} oracle_mean={sum(d['oracle'])/len(d['oracle']):.3f} "
              f"oracle_min={min(d['oracle']):.2f} empty_max={max(d['empty']):.2f} perturbed_mean={sum(d['perturbed'])/len(d['perturbed']):.3f}")
    print("failures:", len(fails)); [print(x) for x in fails[:15]]
    json.dump(dict(failures=fails), open(ROOT / "validation_local.json", "w"), indent=1)
