"""The benchmark measures. Definitions are those used for the paper's baselines.

False alarms are reported at two jitter (action-noise) levels. Training windows include jitter 0.3 labelled as nominal
physics, so a detector fitted on them has seen it (false_alarms_seen). Jitter 0.1 never appears in training
(false_alarms_unseen). A low rate at 0.3 alone does not show that a detector ignores unfamiliar states.
"""
import numpy as np
from scipy.stats import rankdata

MEASURES = ['matched_detection', 'mild_sensitivity', 'false_alarms_seen', 'false_alarms_unseen', 'harmful_detection']
MILD = (0.85, 1.18)


def auroc(pos, neg):
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    ranks = rankdata(np.concatenate([pos, neg]))
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def measures(heldout, s_held, s_matched, matched_setting, harmful=None):
    """Measures from scores (higher = more evidence of changed physics).

    s_held: one score per held-out window. s_matched: (settings, windows). harmful: one flag per setting, if the
    default label (return below half of nominal, with the benchmark's termination rule) is to be replaced.
    """
    s_held, s_matched = np.asarray(s_held, float), np.asarray(s_matched, float)
    if s_held.shape != heldout.setting.shape or s_matched.ndim != 2:
        raise ValueError('need one score per held-out window and a (settings, windows) array of matched scores')
    if not (np.isfinite(s_held).all() and np.isfinite(s_matched).all()):
        raise ValueError('scores must be finite')
    nominal = heldout.setting == 0
    familiar = nominal & (heldout.noise == 0)
    harmful = heldout.harmful if harmful is None else harmful
    jitter = lambda level: nominal & np.isclose(heldout.noise, level)
    # 5% alarm threshold on held-out nominal windows, calibrated on half the episodes, averaged over the two halves
    eps = np.unique(heldout.episode[familiar])
    folds = [familiar & np.isin(heldout.episode, eps[i::2]) for i in (0, 1)]
    thresholds = [np.quantile(s_held[f], 0.95) for f in folds]
    fire = lambda sel: float(np.mean([np.mean(s_held[sel] > t) for t in thresholds]))
    matched, mild, harm = [], [], []
    for j in range(1, len(heldout.names)):
        k = int(np.flatnonzero(matched_setting == j)[0])
        matched.append(auroc(s_matched[k], s_matched[0]))
        sel = heldout.setting == j
        if not sel.any():          # some agents fall before 20 steps under some settings
            continue
        levels = list(heldout.settings[j].values())
        if len(levels) == 1 and levels[0] in MILD:
            mild.append(auroc(s_held[sel], s_held[familiar]))
        if harmful[j]:
            harm.append(fire(sel))
    mean = lambda v: float(np.mean(v)) if v else np.nan
    return {'matched_detection': mean(matched), 'mild_sensitivity': mean(mild),
            'false_alarms_seen': fire(jitter(0.3)), 'false_alarms_unseen': fire(jitter(0.1)),
            'harmful_detection': mean(harm),
            'nominal_rate': float(np.mean([np.mean(s_held[folds[1 - i]] > thresholds[i]) for i in (0, 1)]))}


def evaluate(agent, detector):
    """Fit a detector on one agent's training windows and score it on the held-out ones.

    detector.fit(train) sees training windows only. detector.score(s, a, s2) returns one number per window.
    """
    detector.fit(agent.train)
    h, m = agent.heldout, agent.matched
    s_matched = np.stack([np.asarray(detector.score(m.s, m.a, s2)) for s2 in m.s2])
    return measures(h, detector.score(h.s, h.a, h.s2), s_matched, m.setting)


def score_embeddings(agent, e_train, e_held, e_matched):
    """Measures for an encoder, from its embeddings; score = distance to the centroid of nominal training windows."""
    ref = (agent.train.setting == 0) & (agent.train.noise == 0)
    c = e_train[ref].mean(axis=0)
    dist = lambda e: np.linalg.norm(e - c, axis=-1)
    return measures(agent.heldout, dist(e_held), dist(e_matched), agent.matched.setting)


def meets_target(m):
    """At most 10% false alarms at both jitter levels and at least 90% of harmful windows detected."""
    return m['false_alarms_seen'] <= 0.1 and m['false_alarms_unseen'] <= 0.1 and m['harmful_detection'] >= 0.9


def summarize(rows):
    """Median over agents per task. rows: list of dicts with 'task' and the measures. Tasks are never pooled."""
    tasks = list(dict.fromkeys(r['task'] for r in rows))
    return {t: {m: float(np.nanmedian([r[m] for r in rows if r['task'] == t])) for m in MEASURES} for t in tasks}
