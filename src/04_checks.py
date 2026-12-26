import mne
import numpy as np
from mne.datasets import eegbci
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import (GroupKFold, RepeatedStratifiedKFold,
                                     StratifiedKFold, cross_val_predict,
                                     cross_val_score)
from sklearn.pipeline import Pipeline

mne.set_log_level("WARNING")

subjects = range(1, 21)


def load_subject(subject):
    # Same as in 03_across_subjects.py
    paths = eegbci.load_data(subjects=[subject], runs=[4, 8, 12])
    raw = mne.concatenate_raws([mne.io.read_raw_edf(path, preload=True)
                                for path in paths])
    raw.filter(7.0, 30.0)
    events, _ = mne.events_from_annotations(raw, event_id={"T1": 0, "T2": 1})
    epochs = mne.Epochs(raw, events, event_id={"left": 0, "right": 1},
                        tmin=0.5, tmax=2.5, baseline=None, preload=True)
    return epochs.get_data(copy=False), epochs.events[:, 2]


csp = CSP(n_components=4, log=True)
lda = LinearDiscriminantAnalysis()
clf = Pipeline([("csp", csp), ("lda", lda)])

X, y = load_subject(1)

# A single 5-fold split depends a lot on the seed
scores = []
for seed in range(20):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    scores.append(cross_val_score(clf, X, y, cv=cv).mean())
print(f"S1, one split with 20 seeds: {min(scores):.2f} to {max(scores):.2f}")

# Leakage: fit CSP on all epochs before the cross-validation. The labels are
# shuffled, so anything clearly above 0.50 is wrong
rng = np.random.default_rng(0)
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
leaky, correct = [], []
for _ in range(20):
    y_shuffled = rng.permutation(y)
    features = csp.fit_transform(X, y_shuffled)
    leaky.append(cross_val_score(lda, features, y_shuffled, cv=cv).mean())
    correct.append(cross_val_score(clf, X, y_shuffled, cv=cv).mean())
print(f"S1, shuffled labels, CSP on all data: {np.mean(leaky):.2f}")
print(f"S1, shuffled labels, CSP in pipeline: {np.mean(correct):.2f}")

# New subjects, without alignment
X, X_scaled, y, groups = [], [], [], []
for subject in subjects:
    X_subject, y_subject = load_subject(subject)
    X.append(X_subject)
    X_scaled.append(X_subject / X_subject.std())  # same amplitude for everyone
    y.append(y_subject)
    groups += [subject] * len(y_subject)

X = np.concatenate(X)
X_scaled = np.concatenate(X_scaled)
y = np.concatenate(y)
groups = np.array(groups)

cv = GroupKFold(n_splits=5)
y_pred = cross_val_predict(clf, X, y, groups=groups, cv=cv)
for s in subjects:
    print(f"S{s}: guessed left on {np.sum(y_pred[groups == s] == 0)} of 45")

y_pred = cross_val_predict(clf, X_scaled, y, groups=groups, cv=cv)
print(f"New subjects, scaled amplitude: {np.mean(y_pred == y):.2f}")
