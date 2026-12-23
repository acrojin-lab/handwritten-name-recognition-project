# Handwritten Name Recognition

A Streamlit application for classifying handwritten Latin-script names, exploring handwriting clusters and routing prediction events through n8n.

## Application

- **Data and preprocessing** shows dataset examples, class counts, split sizes and image preprocessing.
- **Models** compares KNN, RBF SVM, Random Forest, logistic regression and decision tree using validation metrics, cross-validation and confusion matrices.
- **Clustering** provides K-means and Gaussian mixture views, silhouette comparisons and PCA plots.
- **Predict / n8n** accepts a cropped word image and displays the predicted label, class scores and cluster. A configured webhook can receive the prediction.
- **Pretrained handwriting OCR** can read the cropped word as text and check for an exact match to a dataset label. It runs separately from the classifiers in the Models view.
- **Paper sheet** detects separated lines on a page and displays a suggested name and score for each line.

## Dataset and features

The public [Kaggle Handwriting Recognition dataset](https://www.kaggle.com/datasets/landlord/handwriting-recognition) is listed as CC0. The application selects 25 labels using training-set frequencies and uses 22,500 training, 3,756 validation and 3,785 test images.

Images are converted to grayscale, resized with aspect-preserving padding and represented by HOG features. The spatial Random Forest also uses ink-density zones and horizontal and vertical profiles. Scaling and PCA for the classifiers are fitted within training folds during cross-validation.

## Results

| Model | 3-fold CV accuracy | Validation accuracy | Validation macro F1 |
| --- | ---: | ---: | ---: |
| Random Forest, HOG + spatial features | 89.02% | 90.23% | 89.80% |
| Random Forest, HOG | 87.97% | 89.94% | 89.51% |
| RBF SVM | 79.10% | 81.2% | 80.6% |
| KNN | 68.00% | 69.7% | 69.2% |
| Logistic regression | 60.26% | 61.71% | 61.10% |
| Decision tree | 43.12% | 44.25% | 43.69% |

The spatial forest was selected using validation accuracy. Its official test score has not been measured. The HOG baseline has separate test results in [the baseline report](reports/kaggle_names_25_names_900.json). Detailed comparisons are in [reports](reports/).

## Local setup

Install Python 3.12 and create an environment from the project directory.

```powershell
py -3.12 -m venv .venv
./.venv/Scripts/python.exe -m pip install -r requirements.txt
```

Download the dataset ZIP and place it at `data/raw/english_names/kaggle_handwriting_recognition.zip`. The raw archive and trained model caches are excluded from Git.

Generate the dashboard's additional model artifacts in order. Training can take considerable time and memory.

```powershell
./.venv/Scripts/python.exe experiments/rf_25_search.py
./.venv/Scripts/python.exe experiments/rf_25_feature_search.py
./.venv/Scripts/python.exe experiments/model_extensions.py
./.venv/Scripts/python.exe -m streamlit run app.py
```

The dashboard caches its baseline training run in `models/dashboard_cache`. Model artifacts are loaded when their data signatures match the current run.

## n8n integration

Import [the workflow](n8n/attendance-webhook.json) into n8n, configure the Google Sheets nodes and activate the workflow. Enter its production webhook URL in the prediction view. The workflow routes a single prediction to the present or review branch using the supplied score threshold.

The event uses a public-dataset label prefixed with `DEMO-`. Paper-sheet suggestions remain in the dashboard for inspection and are not sent automatically.

## Scope and limitations

The classifier chooses among 25 known Latin-script labels. An unfamiliar name can receive a high score for an incorrect label. The dataset has no writer IDs, so writer-independent performance cannot be established. The system does not verify a writer's identity or establish attendance.

## Optional handwriting OCR

The Predict tab also supports the pretrained `microsoft/trocr-base-handwritten` reader for one cropped word or text line. The Paper sheet tab uses it to read one name per line, filters short ruled-paper lines, and matches the OCR text to the known dataset labels. A one-character match is marked for review. Install the optional packages with `python -m pip install -r requirements-ocr.txt`; the first OCR use downloads the model into the ignored local `models/huggingface` cache. TrOCR reads text rather than selecting a class, so its text suggestion is shown separately and must be checked by a person. The n8n demo button sends the classifier's result.

## Project report

[Handwritten Name Recognition report](docs/Pattern_Recognition_Report.pdf)

## Project team

Ahmed Safaa Eldeen, Ahmed Alaa Eldeen, Youssef Bahaa Ali, Maria Rafaat Latif, Merolla Emad Edward

