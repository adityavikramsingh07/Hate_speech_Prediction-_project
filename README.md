# Hate Speech Detection

Sorts English comments into three groups: hate speech, offensive but not hate, or neither. It has a fast model you can run on any laptop, and an earlier notebook that compares an RNN, an LSTM and BERT.

![Tests](https://github.com/adityavikramsingh07/Hate_speech_Prediction-_project/actions/workflows/tests.yml/badge.svg)

> The dataset contains real offensive tweets, including slurs.

![Web page checking a friendly comment](docs/app.png)

## Results

Tested on 4,957 tweets the model never saw:

| Model | Accuracy | Macro F1 |
|---|---|---|
| Always guess the most common class | 77.4% | 0.29 |
| **TF-IDF + logistic regression (this repo)** | **88.6%** | **0.74** |

![Confusion matrix](docs/confusion_matrix.png)

**Why macro F1?** Only 6% of the tweets are hate speech. A model that never finds any hate speech still gets 77% accuracy, so accuracy alone is misleading. Macro F1 counts each class equally.

**Where it fails:** it finds 49% of real hate speech. Most of the rest is called "offensive". The line is unclear for people too: they all agreed on only 18% of the hate speech tweets.

### Notebook: RNN, LSTM and BERT

[`notebooks/rnn_lstm_bert_on_ethos.ipynb`](notebooks/rnn_lstm_bert_on_ethos.ipynb) uses a different, much smaller dataset (ETHOS, 998 comments, hate or not hate), so do not compare its numbers with the table above.

| Model | Test accuracy | F1 for hate speech |
|---|---|---|
| Simple RNN | 57% | 0.26 |
| LSTM | 70% | 0.66 |
| Fine-tuned BERT | **77%** | **0.74** |

BERT wins because it already knows English before training. The LSTM got 100% on its training data but 70% on new data, which means it memorised the examples.

## Run it

```bash
git clone https://github.com/adityavikramsingh07/Hate_speech_Prediction-_project.git
cd Hate_speech_Prediction-_project
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run app.py             # web page to try it
python train.py                  # train, print the results, save the model
pytest                           # tests
```

Training takes about 10 seconds on a laptop. You need Python 3.11 or newer.

## How it works

1. **Clean:** remove links and retweet marks. Replace user names with one word, so the model does not learn who is speaking.
2. **Turn text into numbers:** TF-IDF on words and word pairs, plus pieces of words, which catches misspellings.
3. **Classify:** logistic regression with class weights, so the rare class is not ignored.
4. **Check:** the test tweets are kept apart from the start, with the same share of each class.

```
model.py     cleaning, model and scoring
train.py     trains and prints the results
app.py       Streamlit page
data/        labelled tweets
notebooks/   RNN, LSTM and BERT comparison
tests/       checks the cleaning, the split and the quality
```

## Data

- `data/labeled_data.csv`: Davidson, Warmsley, Macy and Weber, *Automated Hate Speech Detection and the Problem of Offensive Language*, ICWSM 2017 ([source](https://github.com/t-davidson/hate-speech-and-offensive-language))
- ETHOS: Mollas et al., *ETHOS: a multi-label hate speech detection dataset*, 2022 ([source](https://github.com/intelligence-csd-auth-gr/Ethos-Hate-Speech-Dataset)). It is not included here. Download the binary CSV to run the notebook.

## Use it carefully

[Davidson, Bhattacharya and Weber (2019)](https://aclanthology.org/W19-3504/) found that models trained on this dataset, and on four similar ones, label tweets in African American English as abusive much more often. Do not use this to remove comments or punish people without a human check.
