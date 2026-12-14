# Fine-Grained Emotion Detection Using Transformer-Based NLP

A single-page Flask application that analyzes English text with the pretrained Hugging Face model [`j-hartmann/emotion-english-distilroberta-base`](https://huggingface.co/j-hartmann/emotion-english-distilroberta-base). It returns actual model scores for anger, disgust, fear, joy, neutral, sadness, and surprise.

The app also supports optional batch analysis from one-sentence-per-line input or a CSV containing a `text` column. Batch predictions can be downloaded as a CSV. No dataset is required for normal prediction.

## Requirements

- Python 3.10 or newer
- Internet access the first time the model is loaded (the model is then cached by Hugging Face)

## Setup and run

From the project directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000). The first prediction downloads and initializes the pretrained model; later predictions reuse the in-memory model and Hugging Face cache. PyTorch uses a CUDA device when one is available and otherwise runs on CPU.

## Use

1. Type or paste English text, or select an example sentence.
2. Select **Analyze emotion** to see the dominant category, confidence, top three scores, all seven scores, and the score chart.
3. Use **Clear** to reset the single-text analysis.
4. Expand **Analyze multiple texts** to enter one sentence per line or upload a CSV with a `text` header. Batch results include each prediction, a distribution chart, and a CSV download.

Single-text inputs are limited to 1,000 characters; longer text is safely shortened before inference and the interface notes this. CSV uploads are limited to 5 MB, and batches are capped at 2,000 valid texts. Text is processed in memory and is not saved by this application.

## Model and interpretation

The application reads the emotion labels from the pretrained model configuration and displays its softmax probabilities. Input tokenization is truncated to the model's supported context length.

**A confidence score is the model's probability for its own prediction. It is not a measure of accuracy and does not guarantee a person's actual emotional state.** The application provides text classification estimates only.

## Project structure

```text
app.py                 Flask routes and JSON APIs
model_utils.py         Thread-safe, cached access to the model
src/emotion_model.py   Hugging Face tokenizer and PyTorch inference
src/data_processing.py Input and CSV validation
src/evaluation.py      Optional offline evaluation helpers
templates/index.html   Single-page dashboard
static/css/style.css   Responsive dark dashboard styling
static/js/script.js    Input interactions, API calls, and Chart.js charts
requirements.txt       Python dependencies
```

## Tests

Run the local validation and API tests from the project directory:

```powershell
python -m unittest discover -s tests -t . -v
```

These tests do not download the model. The first real prediction requires access to Hugging Face unless the model is already cached locally.
