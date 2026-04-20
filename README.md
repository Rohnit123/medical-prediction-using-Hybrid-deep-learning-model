# AI Disease Prediction System

Medical prediction scaffold with two modes:
- image-based disease prediction
- clinical-data prediction from manual inputs or CSV training data

## Project Structure

```text
disease_prediction_project/
|-- app.py
|-- datasets/
|   |-- images/
|   |   |-- train/
|   |   `-- test/
|   |-- tabular/
|   |-- raw_archives/
|   `-- metadata/
|-- model/
|   `-- hybrid_model.h5
|-- requirements.txt
|-- README.md
`-- src/
    |-- __init__.py
    |-- model.py
    |-- preprocess.py
    `-- train.py
```

## Setup

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Put your dataset into this structure:

```text
datasets/images/
|-- train/
|   |-- disease/
|   `-- normal/
`-- test/
    |-- disease/
    `-- normal/
```

3. Train the model:

```bash
python -m src.train
```

4. Optional: train the clinical-data model:

```bash
python -m src.train_tabular
```

5. Launch the Streamlit app:

```bash
streamlit run app.py
```

## Clinical Data Model

The app supports a second prediction mode based on structured patient data.

- Training CSV: `data/clinical_data.csv`
- Target column: `disease`
- Output files:
  - `model/tabular_model.joblib`
  - `model/tabular_model_metadata.json`

You can replace the sample CSV with your own dataset as long as it keeps:
- one row per patient
- feature columns such as age, fever, oxygen level, symptoms, lab values
- one target column named `disease`

## Image Classes

The image pipeline is folder-driven:

```text
datasets/images/
|-- train/
|   |-- normal/
|   |-- pneumonia/
|   |-- tuberculosis/
|   `-- covid/
`-- test/
    |-- normal/
    |-- pneumonia/
    |-- tuberculosis/
    `-- covid/
```

If you keep only `normal` and `disease`, the image model works as binary classification.
If you add more class folders, retrain the image model and the app will show the predicted disease name.

## Suggested Datasets

- Chest X-ray pneumonia
- Brain tumor MRI
- COVID detection
