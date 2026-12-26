from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np
from mne.datasets import eegbci
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

mne.set_log_level("WARNING")  # only show MNE warnings and errors

subject = 1  # 7 has the highest accuracy of the first 20

# Same loading steps as in 01_explore_signal.py
paths = eegbci.load_data(subjects=[subject], runs=[4, 8, 12])
raw_objects = [mne.io.read_raw_edf(path, preload=True) for path in paths]
raw = mne.concatenate_raws(raw_objects)
eegbci.standardize(raw)
raw.set_montage("colin27_1005")

# Keep 7-30 Hz, where the mu and beta rhythms are. This also removes
# slow drifts and the 60 Hz line noise
raw.filter(7.0, 30.0)

# T1 = left fist, T2 = right fist. Rest (T0) is left out.
events, _ = mne.events_from_annotations(raw, event_id={"T1": 0, "T2": 1})

# One epoch per trial, from 1 s before the cue to 4 s after.
# No baseline correction since the filter already took out slow offsets.
epochs = mne.Epochs(raw, events, event_id={"left": 0, "right": 1},
                    tmin=-1.0, tmax=4.0, baseline=None, preload=True)

# Use 0.5-2.5 s after the cue. The first half second mostly reflects
# seeing the cue on screen
epochs_crop = epochs.copy().crop(tmin=0.5, tmax=2.5)

X = epochs_crop.get_data(copy=False)  # shape (epochs, channels, times) = (45, 64, 321)
y = epochs_crop.events[:, 2]          # label of each epoch: 0 = left, 1 = right

print(np.bincount(y))  # number of left and right epochs, 23 and 22 for subject 1

# CSP learns 4 spatial filters from the training epochs and turns each epoch
# into 4 numbers, the log-variance of each filtered signal. LDA then
# separates left from right using those 4 numbers.
csp = CSP(n_components=4, log=True)
lda = LinearDiscriminantAnalysis()

# In a pipeline, CSP is refit on the training part of every fold.
# Fitting CSP on all epochs first would leak the test epochs into training
clf = Pipeline([("csp", csp), ("lda", lda)])

# 5-fold CV repeated 10 times with different shuffles. With only 45 epochs
# a single split gives a noisy estimate.
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
scores = cross_val_score(clf, X, y, cv=cv)

print(f"Mean accuracy: {scores.mean():.2f} +/- {scores.std():.2f} "
      f"over {len(scores)} folds (chance level: 0.50)")

# Fit on all epochs, only to plot the patterns (not used for the score)
csp.fit(X, y)
fig = csp.plot_patterns(epochs.info, components=range(4))

Path("figures").mkdir(exist_ok=True)
fig.savefig(f"figures/csp_patterns_s{subject}.png", dpi=150)
plt.show()
