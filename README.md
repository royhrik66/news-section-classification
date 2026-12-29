# How Little Text Is Enough? News Section Classification

Can a model sort a news article into the right section from only its headline and a one-sentence description? This project compares ten models on 9,991 articles from The Indian Express, covering business, education, entertainment, sports and technology.

**Main result:** a fine-tuned BERT model reached **97.94% macro F1** on the test set. Logistic Regression came close at 96.87% and beat all six recurrent networks.

![Test macro F1 by model](results/figures/model_ranking.png)

## Results

| Model | Test accuracy | Test macro F1 |
|---|---|---|
| **BERT (fine-tuned)** | **97.93%** | **97.94%** |
| Logistic Regression | 96.86% | 96.87% |
| Naive Bayes | 95.93% | 95.93% |
| Bidirectional GRU | 95.33% | 95.34% |
| LSTM | 95.06% | 95.08% |
| GRU | 94.73% | 94.74% |
| Bidirectional LSTM | 94.53% | 94.53% |
| Bidirectional SimpleRNN | 94.26% | 94.23% |
| SimpleRNN | 93.33% | 93.35% |
| Random Forest | 91.86% | 91.90% |

All 30 tuning runs are in [`results/tuning_runs.csv`](results/tuning_runs.csv).

### How much text is needed?

| Input | Average words | Test macro F1 |
|---|---|---|
| Headline only | 9.7 | 93.35% |
| Headline + description | 24.9 | 96.87% |
| Full article | 125.9 | 98.14% |

The description adds 3.5 points for about 15 extra words. The full article adds only 1.3 more points for about 100 extra words.

### Is the model just memorising names?

Mostly not. Replacing capitalised words, which are usually names, lowered macro F1 by 3.6 points, from 96.87% to 93.28%.

### Where do the models go wrong?

Every model confuses business and technology most often. These two sections also share many common headline words.

## Data problems found and fixed

- **Label leakage:** 9,988 of 10,000 article URLs contained the section name, so the URL column was removed.
- **Duplicates:** nine repeated articles were removed before splitting the data.
- The TF-IDF vocabulary was built from the training set only, and settings were chosen on the validation set.

## Method

1. Clean the text for the classical and recurrent models. BERT gets the original text.
2. Split the data 70/15/15 with balanced classes.
3. Tune each model with three settings and choose the best by validation macro F1.
4. Test the chosen version of each model once.

## Run it

1. Open [`notebooks/news_classification.ipynb`](notebooks/news_classification.ipynb) in [Google Colab](https://colab.research.google.com/github/royhrik66/news-section-classification/blob/main/notebooks/news_classification.ipynb) and choose a T4 GPU.
2. Download the [dataset from Kaggle](https://www.kaggle.com/datasets/banuprakashv/news-articles-classification-dataset-for-nlp-and-ml) and save the five CSV files in Google Drive. The data is not included here.
3. Change `data_folder` in the notebook to your folder, then run all cells.

To run it outside Colab, install `requirements.txt` and remove the Google Drive cells.

## Limitations

The articles come from one publisher, the results use one data split, and the name test treats every capitalised word as a name.

## Team

Course project for CSE440 (Natural Language Processing II), BRAC University: Hrik Roy, Ehsan Ul Haque Fahim, Towfique Nishad and Chinmoy Bhowmick.
