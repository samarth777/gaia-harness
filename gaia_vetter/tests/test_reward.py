"""Gated v2 reward: a wrong verdict never earns more than 0.25; negatives need raw-data evidence."""
import pytest

from gaia_vetter.reward import WRONG_VERDICT_CAP, score
from gaia_vetter.tasks import load_labels, load_tasks
from gaia_vetter.tools import VERDICTS, Episode

TASKS = load_tasks()
LABELS = load_labels()
WHY = {"SPURIOUS_ARTIFACT": "jackknife refit collapses and scan-angle harmonics explain the signal",
       "STELLAR_BINARY_IMPOSTOR": "eclipses in the folded light curve: luminous companion"}


def first(verdict):
    t = next(t for t in TASKS if LABELS[t["task_id"]]["ground_truth_verdict"] == verdict)
    return t, LABELS[t["task_id"]]


def episode(task, label, verdict=None, rationale=None, raw=True):
    ep = Episode(task)
    sid = task["source_id"]
    if raw:
        ep.call("run_python", {"code": f"import gaia_local as gl\nprint(len(gl.epoch_astrometry({sid})), len(gl.epoch_photometry({sid})))"})
    else:
        ep.call("run_sql", {"query": f"SELECT * FROM orbital_solutions WHERE source_id={sid}"})
    mf = label["expected_mass_function_msun"]
    ep.call("submit_verdict", {"verdict": verdict or label["ground_truth_verdict"],
                               "mass_function_msun": mf * 1.03 if label["require_mass_calculation"] else None,
                               "companion_mass_msun": None,
                               "rationale": WHY.get(label["ground_truth_verdict"], "stable orbit") if rationale is None else rationale})
    return ep


@pytest.mark.parametrize("verdict", VERDICTS)
def test_perfect_episode_scores_one(verdict):
    task, label = first(verdict)
    assert score(label, episode(task, label))["reward"] == 1.0


@pytest.mark.parametrize("verdict", VERDICTS)
def test_wrong_verdict_is_capped(verdict):
    task, label = first(verdict)
    wrong = next(v for v in VERDICTS if v != verdict)
    s = score(label, episode(task, label, verdict=wrong))
    assert s["verdict"] == 0 and s["reward"] <= WRONG_VERDICT_CAP


@pytest.mark.parametrize("verdict", ["SPURIOUS_ARTIFACT", "STELLAR_BINARY_IMPOSTOR"])
def test_negatives_need_raw_data_not_just_words(verdict):
    task, label = first(verdict)
    s = score(label, episode(task, label, raw=False))
    assert s["physics"] == 0 and s["evidence"] == 0


def test_no_submission_scores_zero():
    task, label = first("DORMANT_BH")
    assert score(label, Episode(task))["reward"] == 0.0


def test_loops_and_duplicates_lose_efficiency():
    task, label = first("DORMANT_BH")
    ep = Episode(task)
    for _ in range(10):
        ep.call("run_sql", {"query": "select 1"})
    ep.call("submit_verdict", {"verdict": label["ground_truth_verdict"], "mass_function_msun": None, "rationale": ""})
    assert score(label, ep)["efficiency"] == 0.0


def test_expected_mass_function_matches_mirror_columns():
    import json
    task, label = first("EXOPLANET_CANDIDATE")
    out = Episode(task).call("run_sql", {"query": f"SELECT pow(semi_major_axis/parallax,3)/pow(period/365.25,2) AS f FROM orbital_solutions WHERE source_id={task['source_id']}"})
    assert json.loads(out)[0]["f"] == pytest.approx(label["expected_mass_function_msun"], rel=1e-6)
