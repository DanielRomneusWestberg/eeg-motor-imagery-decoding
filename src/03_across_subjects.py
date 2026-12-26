from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np
from mne.datasets import eegbci
from mne.decoding import CSP
from scipy.linalg import fractional_matrix_power
from scipy.stats import ttest_1samp
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import (GroupKFold, RepeatedStratifiedKFold,
                                     cross_val_predict, cross_val_score)
from sklearn.pipeline import Pipeline

mne.set_log_level("WARNING")

subjects = range(1, 21)  # first 20 of the 109 subjects


def load_subject(subject):
    # Same preprocessing as in 02_within_subject.py
    paths = eegbci.load_data(subjects=[subject], runs=[4, 8, 12])
    raw = mne.concatenate_raws([mne.io.read_raw_edf(path, preload=True)
                                for path in paths])
    raw.filter(7.0, 30.0)
    events, _ = mne.events_from_annotations(raw, event_id={"T1": 0, "T2": 1})
    epochs = mne.Epochs(raw, events, event_id={"left": 0, "right": 1},
                        tmin=0.5, tmax=2.5, baseline=None, preload=True)
    return epochs.get_data(copy=False), epochs.events[:, 2]


def align(X_subject):
    # Euclidean alignment (He & Wu 2020). R is the person's mean covariance
    # over epochs, and becomes the identity matrix for everyone after this.
    # No labels are used, but it needs EEG from the test person
    R = np.mean([x @ x.T / x.shape[1] for x in X_subject], axis=0)
    return fractional_matrix_power(R, -0.5) @ X_subject


def score_new_subjects(X, y, groups):
    # Train on 16 people, test on the other 4. GroupKFold keeps all epochs
    # from one person on the same side of the split
    y_pred = cross_val_predict(clf, X, y, groups=groups, cv=GroupKFold(n_splits=5))
    return np.array([np.mean(y_pred[groups == s] == y[groups == s])
                     for s in subjects])


clf = Pipeline([("csp", CSP(n_components=4, log=True)),
                ("lda", LinearDiscriminantAnalysis())])

# Within-subject: train and test on the same person, same CV as in 02
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)

X, X_aligned, y, groups, within = [], [], [], [], []
for subject in subjects:
    X_subject, y_subject = load_subject(subject)
    within.append(cross_val_score(clf, X_subject, y_subject, cv=cv).mean())
    X.append(X_subject)
    X_aligned.append(align(X_subject))
    y.append(y_subject)
    groups += [subject] * len(y_subject)  # which person each epoch is from

X = np.concatenate(X)
X_aligned = np.concatenate(X_aligned)
y = np.concatenate(y)
groups = np.array(groups)
within = np.array(within)

across = score_new_subjects(X, y, groups)
aligned = score_new_subjects(X_aligned, y, groups)

for s, w, a, al in zip(subjects, within, across, aligned):
    print(f"S{s}: within {w:.2f}, across {a:.2f}, aligned {al:.2f}")

# Mean and SD over subjects, with a one-sided t-test against chance
for name, scores in [("Within", within), ("Across", across), ("Aligned", aligned)]:
    p = ttest_1samp(scores, 0.5, alternative="greater").pvalue
    print(f"{name}: {scores.mean():.2f} +/- {scores.std(ddof=1):.2f} (p = {p:.3f})")

# Best within-subject score first
order = np.argsort(-within)
names = [f"S{subjects[i]}" for i in order]

fig, ax = plt.subplots(figsize=(9, 5))
ax.vlines(names, across[order], aligned[order], color="lightgray")
ax.plot(names, within[order], "o", label=f"Within-subject (mean {within.mean():.2f})")
ax.plot(names, across[order], "D", label=f"New subjects (mean {across.mean():.2f})")
ax.plot(names, aligned[order], "s", label=f"New subjects, aligned (mean {aligned.mean():.2f})")
ax.axhline(0.5, color="gray", label="Chance")
# About what one subject needs to beat chance with 45 epochs
ax.axhline(0.64, color="gray", linestyle="--", label="p < 0.05")
ax.set(xlabel="Subject", ylabel="Accuracy", title="Imagined left vs right fist, CSP + LDA")
ax.legend()

Path("figures").mkdir(exist_ok=True)
fig.savefig("figures/within_vs_across.png", dpi=150)
plt.show()
