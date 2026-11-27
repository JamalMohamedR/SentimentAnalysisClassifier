# Sentiment Analysis Classifier

A small command-line sentiment classifier for movie reviews. It trains an NLTK Naive Bayes model on a labelled review dataset (`positive` / `negative`), saves the trained model to disk, and then classifies any text you type in.

## How it works

1. **Clean** – lowercase the text, strip HTML tags (e.g. `<br />`), remove non-letter characters and collapse extra whitespace.
2. **Preprocess** – tokenize with NLTK, drop stopwords and non-alphabetic tokens, then lemmatize with `WordNetLemmatizer`.
3. **Extract features** – bag-of-words presence features, e.g. `{"wonderful": True, "film": True, ...}`.
4. **Train** – 80/20 train/test split (`random_state=42`), then `nltk.classify.NaiveBayesClassifier.train`.
5. **Save / load** – the trained model is pickled to `naive_bayes_classifier.pkl` and reused on later runs.
6. **Predict** – your input goes through the same preprocessing and feature extraction, and the classifier prints the predicted sentiment.

## Project structure

```
SentimentAnalysisClassifier/
├── main.py                      # Entry point: loads the model and asks for text, or trains if no model exists
├── mypackage/
│   ├── __init__.py              # Empty; marks the folder as a package
│   ├── module1.py               # Text cleaning, preprocessing, feature extraction, training and evaluation
│   └── module2.py               # Loads the saved model and classifies user input
├── data.csv                     # Training data: ~50,000 reviews, columns `review`, `sentiment`
├── naive_bayes_classifier.pkl   # Pre-trained model (~13 MB)
└── venv/                        # Committed virtual environment (Windows layout)
```

### File details

**`main.py`**
Checks whether `naive_bayes_classifier.pkl` exists.
- If it does, it loads the model, asks `Enter your text for sentiment analysis:` and prints the prediction.
- If it does not, it calls `main()` from `module1.py` to train and save a model.

**`mypackage/module1.py`**
- `clean_text(text)` – lowercases and removes HTML, special characters and extra whitespace.
- `preprocess_text(text)` – tokenizes, removes stopwords and non-alphabetic tokens, lemmatizes.
- `extract_features(words)` – returns `{word: True}` for each token.
- `main()` – reads `data.csv`, drops empty rows, cleans and preprocesses every review (with `tqdm` progress bars), builds features, splits the data, trains or loads the classifier, prints test accuracy and the 10 most informative features, and saves the model.

**`mypackage/module2.py`**
- `input_taking(inputed_text)` – preprocesses the text, extracts features, loads the pickled classifier and prints the predicted sentiment.

**`data.csv`**
Two columns: `review` (raw review text, containing HTML such as `<br />`) and `sentiment` (`positive` or `negative`). It has about 50,000 rows, which matches the size of the well-known IMDB movie review dataset.

## Requirements

- Python 3.10 (the committed bytecode is `cpython-310`)
- `nltk`
- `pandas`
- `scikit-learn`
- `tqdm`

```bash
pip install nltk pandas scikit-learn tqdm
```

NLTK data is needed once. The download lines in `module1.py` are commented out, so run this first:

```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
```

Depending on your NLTK version you may also need `punkt_tab`.

## Usage

```bash
python main.py
```

Run it from the project root, because the data and model files are loaded by relative path.

Example session:

```
Classifier loaded successfully from file.
Enter your text for sentiment analysis: This movie was absolutely wonderful!

Sentiment for the input text: This movie was absolutely wonderful!
Sentiment:) positive
```

### Retraining

Delete `naive_bayes_classifier.pkl` and run `python main.py` again. The script will read `data.csv`, train a new model, print the accuracy and top features, and save the new model.
