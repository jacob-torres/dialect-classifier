# Dialect classification on TIMIT: phonetic features versus pretrained speech models

I built a classifier that predicts which of eight American English dialect regions a speaker comes from, using the TIMIT speech corpus. The project compares a classical phonetics-based baseline (vowel formants and logistic regression) with a pretrained speech model (wav2vec 2.0), probed layer by layer and then fine-tuned.

The fine-tuned model scored highest, at 33.3% balanced accuracy against 25.3% for the baseline and 12.5% for guessing. But the 95% intervals overlap, so this test set cannot show that it is better. Most of the work went into making the evaluation honest, and the write-up below is about that as much as about the models.

## The question

Can a model tell a speaker's dialect region from a few seconds of read speech, and does a large pretrained model beat features a phonetician would choose by hand?

## Data

TIMIT is a standard speech corpus of American English with these properties:

- 630 speakers, each reading 10 sentences, for 6,300 recordings.
- Eight dialect regions, DR1 to DR8, which are the labels to predict. The region reflects where a speaker grew up, so it is a rough proxy for accent, not a clean accent label.
- A suggested split of 462 training speakers and 168 test speakers, with no speaker in both.
- The speakers are 438 men and 192 women. Regions range from 22 to 77 training speakers.
- Two sentences, called SA, are read by every speaker. The recordings have time-aligned phone labels, which let me find the vowels.

TIMIT is a licensed corpus from the Linguistic Data Consortium. The data is not included in this repository.

TIMIT was a joint effort sponsored by DARPA: MIT, SRI and Texas Instruments designed the text, Texas Instruments recorded the speech, MIT transcribed it, and NIST maintained, verified and prepared it for release.

Citation: Garofolo, J. S., Lamel, L. F., Fisher, W. M., Fiscus, J. G., Pallett, D. S., Dahlgren, N. L., and Zue, V. (1993). *TIMIT Acoustic-Phonetic Continuous Speech Corpus* (LDC93S1). Philadelphia: Linguistic Data Consortium.

## How I kept the evaluation honest

- **Speaker-independent splits.** A model can memorize voices, so no speaker appears in more than one of train, validation and test. The notebooks assert this in code.
- **Validation set for every choice.** Regularization strength, the best layer, and the best training epoch were all chosen on 68 validation speakers held out from training. The 168 test speakers were used once, at the end.
- **Intervals, not single numbers.** Every result has a 95% interval, computed by resampling speakers 2,000 times, because the smallest regions have only 11 test speakers.
- **A "no skill" reference.** Always predicting the biggest region scores 13.7% accuracy and 12.5% balanced accuracy.
- **Balanced accuracy.** This is the average of each region's recall. Ordinary accuracy rewards a model for ignoring the small regions, so I report both.

## Approach

### 1. Classical baseline

For each recording I extracted two kinds of features:

- **Vowel formants.** Using the phone labels, I measured F1, F2 and F3 for ten vowels with Praat (through parselmouth) and normalized them by speaker sex.
- **MFCCs.** Thirteen coefficients, summarized by mean and standard deviation.

I trained logistic regression on formants only, MFCCs only, and both. I tried three setups: one recording at a time, recordings combined per speaker after prediction, and features averaged across each speaker's recordings before prediction. Averaging per speaker works better because a single three-second sentence contains only a few of the ten vowels. In the one-recording setup, 57% of the formant values were missing.

### 2. Class balancing

My first baseline got no speakers right in the three smallest regions. Adding balanced class weights fixed that symptom, but the effect was mixed. Balanced accuracy for the best baseline rose from 20.1% to 25.3%, and three regions went from 0 correct to some, but one region, DR3, dropped from 6 of 26 correct to 0. Balancing moved errors around rather than adding information.

### 3. Pretrained speech model

I used wav2vec 2.0 base, with 95 million parameters, pretrained on English audiobooks, in two stages:

- **Layer probing.** With the model frozen, I averaged each of its 13 layers' outputs per recording and speaker, and trained a logistic regression on each layer. This shows where dialect information lives, and cannot overfit much.
- **Fine-tuning.** I retrained the top six transformer layers and a small classification head, 42.5 million of the 94.4 million parameters. The head uses a learned weighted average over all layers, with balanced class weights and random four-second crops for training. I kept the epoch with the best validation score. Eight epochs took about 10 minutes on a Colab T4 GPU.

## Results

All numbers are on the same 168 test speakers, with recordings combined per speaker. Balanced accuracy comes first, with its 95% interval in brackets.

- Always predict the biggest region: 12.5% balanced accuracy, 13.7% accuracy.
- Classical baseline, vowel formants with balanced weights: 25.3% balanced accuracy (18.3% to 32.8%), about 25% accuracy.
- Frozen wav2vec 2.0, best layer (layer 10): 21.4% balanced accuracy (14.9% to 27.6%), 23.2% accuracy (16.7% to 29.8%).
- Fine-tuned wav2vec 2.0: 33.3% balanced accuracy (26.1% to 40.3%), 37.5% accuracy (29.8% to 44.6%), macro-F1 0.34.

On single recordings the fine-tuned model scored 27.4% accuracy (23.4% to 31.3%), against about 19% for the baseline's best single-recording model.

Other baseline results, for context:

- MFCCs alone scored 16.7% accuracy (11.3% to 22.6%), close to the no-skill level. Adding MFCCs to formants did not help.
- Removing the SA sentences lowered the formant baseline from 25.6% to 22.0% accuracy, within the noise.

Fine-tuned model, by region, in correct test speakers:

- DR3: 13 of 26 (50%), the best.
- DR4: 14 of 32. DR7: 10 of 23. DR2: 11 of 26. DR6: 4 of 11. DR5: 9 of 28.
- DR1 and DR8: 1 of 11 each, the worst. These are among the smallest regions.

By sex, accuracy was 40% for men (45 of 112) and 32% for women (18 of 56).

## What I learned

- **The fine-tuned model has the highest score, but I cannot claim it beats the baseline.** The intervals overlap, which means a test set of 168 speakers is too small to separate them. I would rather say that than overclaim.
- **The layer probe did worse than expected, and its layer choice was optimistic.** Layer 10 scored 34.7% on the validation speakers but 21.4% on test. Validation scores jumped around between neighbouring layers, for example 30.2% for layer 5 and 22.2% for layer 6, which is what noise from 68 speakers looks like. Choosing the best of 13 layers on that set inflated the result.
- **Fine-tuning overfit.** Training loss fell from 2.04 to 0.72 over eight epochs, while validation balanced accuracy per recording stalled between about 24% and 27% after the first epoch. With 394 training speakers, the model starts memorizing voices. Freezing the lower layers helped, but it did not remove the problem.
- **The model leaned on the top layers.** The fine-tuned head weighted layers 10 to 12 most, then layer 9, in line with the probe's best layers. I read that as consistent, not as proof.
- **The sex gap is modest but not zero.** Men were classified correctly somewhat more often than women (40% against 32%). The female sample is small, so this test cannot say whether the gap is real, or rule out a voice-type shortcut.
- **Small regions remain hard.** Even with class balancing, DR1 and DR8 were mostly missed.

## Limitations

- One test set of 168 speakers, with 11 in each of the smallest regions, and one training run with one random seed. Fine-tuning is random, so a repeat could land several points higher or lower.
- TIMIT is 1980s studio-quality read speech from American speakers, labelled by region of childhood residence. Results may not carry over to everyday speech, other recording conditions, other varieties of English, or non-native accents.
- I did not check whether the formant weights per region match what linguists know about those dialects. They are leads, not findings.
- The baseline uses the speaker's sex, taken from the corpus metadata, to set the formant measurement range. A real application would not know it in advance.
- The per-speaker setups need several recordings of the same person at prediction time.

## Responsible use

Accent and dialect classification can be misused for profiling or discrimination, for example in hiring, housing or immigration decisions. This project is a study of methods and is not a tool to deploy. At roughly 33% balanced accuracy over eight classes, its predictions are wrong more often than right, and its error rates differ by region. Any real application would need consent, evidence on much more varied speakers, and a clear, limited purpose.

## Reproduce it

The three notebooks run on Google Colab in this order. Each mounts Google Drive and expects `TIMIT.zip` at `MyDrive/timit/TIMIT.zip`.

1. `timit_setup.ipynb` loads the data and checks the speaker split. It runs on a CPU runtime.
2. `timit_baseline.ipynb` runs the classical baseline, including class balancing. The first run extracts features for all recordings, then caches them. It runs on a CPU runtime.
3. `timit_neural.ipynb` runs layer probing and fine-tuning. It needs a GPU runtime, such as the free T4.

Results print as plain text, so every number above can be read from the notebooks' saved output. Charts come with text descriptions.

The `data/` directory, where I keep a local copy of `TIMIT.zip`, is ignored by git. To run the notebooks, get TIMIT from the Linguistic Data Consortium.

## Tools

Python, pandas, scikit-learn, Praat through parselmouth, librosa, matplotlib, seaborn, PyTorch, Hugging Face Transformers (wav2vec 2.0), Google Colab.

## Next steps

- Repeat the fine-tuning with several random seeds, and report the spread.
- Try HuBERT or WavLM in place of wav2vec 2.0, since the notebook changes by one line.
- Test on a second corpus, such as the Speech Accent Archive, to see whether anything transfers.
- Check the per-region formant patterns against the phonetics literature.
