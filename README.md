# Decoding imagined hand movements from EEG

My first brain-computer interface project. The goal is to train a classifier that can tell from EEG alone whether a person is imagining moving their left or right hand, and to see if it also works on people it has never been trained on.

![Accuracy per subject for the three tests](figures/within_vs_across.png)

## Results

Accuracy for subjects 1-20, mean ± SD over subjects. Chance is 0.50.

| Test | Accuracy | p | Subjects above 0.64 |
|---|---|---|---|
| Within-subject: train and test on the same person | 0.59 ± 0.14 | 0.004 | 6 of 20 |
| New subjects: train on 16 people, test on 4 others | 0.53 ± 0.11 | 0.135 | 2 of 20 |
| New subjects, with alignment | 0.61 ± 0.15 | 0.001 | 8 of 20 |

The p-values are from a one-sided t-test of the 20 accuracies against 0.50. Each person only has 45 trials (epochs), so a single person needs about 0.64 to beat chance at p < 0.05 (dashed line in the figure).

Within-subject accuracy varies a lot, from 0.40 (S6) to 0.98 (S7). Without alignment, the result on new subjects is not clearly above chance.

## Data

[EEG Motor Movement/Imagery Dataset](https://physionet.org/content/eegmmidb/1.0.0/) from PhysioNet: 64-channel EEG sampled at 160 Hz, recorded with BCI2000. I use runs 4, 8 and 12, where the subject imagines opening and closing the left or right fist when a target appears on that side of the screen (T1 = left, T2 = right, T0 = rest). MNE downloads the files automatically the first time the script runs.

## Method

1. Band-pass filter to 7-30 Hz, which covers the mu and beta rhythms.
2. Cut out 0.5-2.5 s after each cue. The first half second is skipped because it mostly reflects seeing the cue.
3. CSP (common spatial patterns, Ramoser et al. 2000) finds 4 weighted combinations of the electrodes whose variance differs as much as possible between left and right.
4. LDA (linear discriminant analysis) separates left from right using the log-variance of those 4 signals.

CSP and LDA are in one scikit-learn `Pipeline`, so both are fitted on the training folds only. Within-subject accuracy is the mean of 5-fold cross-validation repeated 10 times, because a single split is noisy: for subject 1 it gave anything from 0.56 to 0.84 depending on the random seed. For new subjects, `GroupKFold` keeps all epochs from one person on the same side of the split.

## Why new subjects are harder

The strength of the signal and how it spreads over the electrodes differ between people, so a decision boundary learned on some people can end up in the wrong place for others. S2 and S7 have the best within-subject accuracy, but without alignment the model guessed "left" on all 45 of their epochs.

Euclidean alignment (He & Wu 2020) multiplies each person's data by R^(-1/2), where R is that person's mean covariance matrix. After that, everyone has the same mean covariance. S7 goes from 0.51 to 0.84 and S2 from 0.51 to 0.69, while 4 of the 20 subjects get worse.

I tried alignment after seeing the result without it, together with a simpler scaling of each person's amplitude that didn't help (0.53). Alignment uses no labels from the test person, but it does need their EEG to compute R.

## What the model looks at

CSP patterns for S7 (accuracy 0.98) and S1 (0.69):

![CSP patterns for subject 7](figures/csp_patterns_s7.png)

![CSP patterns for subject 1](figures/csp_patterns_s1.png)

S7 has one pattern centred near C4 and one near C3, over the right and left motor cortex, which is where imagined hand movement should show up. I picked S7 because it has the highest accuracy, so it is not a typical subject. In S1 the strongest patterns are at the back of the head and the forehead instead (more about that under Lessons learned).

## Limitations

- 20 of the 109 subjects in the dataset, with 45 epochs each.
- No removal of eye blinks or muscle artifacts.

## Lessons learned

- CSP has to be inside the cross-validation. It uses the labels, so fitting it on all the data first leaks information from the test epochs. With randomly shuffled labels for subject 1, that mistake gave 0.88 on average, even though there was nothing to learn. With CSP inside the pipeline, the same test gave 0.52.
- More data doesn't help if it looks different. My first results on new people were close to chance, even though the model trained on 720 epochs instead of 36. One reason was that the covariance of the signals differs between people, so the decision boundary ended up in the wrong place. Aligning the covariances raised the mean from 0.53 to 0.61.
- Accuracy doesn't show what the model uses. The target is shown on the left or right side of the screen, so a model could get trials right from eye movements or the visual response to the target, without using the imagined movement at all. For subject 1 I expected the patterns to be strongest near C3 and C4, but they were strongest at the back of the head and the forehead. That would fit such an effect, but the patterns alone don't prove it.

## Run it

I used Python 3.14.

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/01_explore_signal.py    # raw signal and spectrum of C3/C4
python src/02_within_subject.py    # one subject, set by `subject` in the script
python src/03_across_subjects.py   # 20 subjects, takes a few minutes
python src/04_checks.py            # leakage, single splits and scaling
```

The scripts save their figures in `figures/`. The data for all 20 subjects is about 150 MB.

## References

- Schalk, G. (2009). EEG Motor Movement/Imagery Dataset (version 1.0.0). PhysioNet. https://doi.org/10.13026/C28G6P
- Schalk, G., McFarland, D. J., Hinterberger, T., Birbaumer, N., & Wolpaw, J. R. (2004). BCI2000: A general-purpose brain-computer interface (BCI) system. *IEEE Transactions on Biomedical Engineering*, 51(6), 1034-1043.
- Pollard, T., et al. (2026). PhysioNet as a global platform for biomedical research. *Nature Health*. https://doi.org/10.1038/s44360-026-00096-z
- Ramoser, H., Müller-Gerking, J., & Pfurtscheller, G. (2000). Optimal spatial filtering of single trial EEG during imagined hand movement. *IEEE Transactions on Rehabilitation Engineering*, 8(4), 441-446. https://doi.org/10.1109/86.895946
- He, H., & Wu, D. (2020). Transfer learning for brain-computer interfaces: A Euclidean space data alignment approach. *IEEE Transactions on Biomedical Engineering*, 67(2), 399-410. https://doi.org/10.1109/TBME.2019.2913914
- Combrisson, E., & Jerbi, K. (2015). Exceeding chance level by chance: The caveat of theoretical chance levels in brain signal classification and statistical assessment of decoding accuracy. *Journal of Neuroscience Methods*, 250, 126-136. https://doi.org/10.1016/j.jneumeth.2015.01.010
