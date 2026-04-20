# AI Project Context: Disease Prediction System

> **Note to AI Agents:** Read this file to understand the project architecture, tech stack, and logic before proposing any modifications or writing new code.

## 1. Project Overview
This project is an **AI Disease Prediction System** designed as a B.Tech Computer Science final year project. It serves as a unified diagnostic dashboard capable of making predictions based on both unstructured medical images (e.g., X-rays, MRIs) and structured clinical data (patient metrics).

## 2. Technology Stack
*   **Frontend / UI:** Streamlit (Dynamic widgets, custom CSS injection, Light/Dark mode adaptive).
*   **Deep Learning (Images):** TensorFlow / Keras.
*   **Machine Learning (Tabular):** Scikit-Learn, XGBoost, Pandas, Numpy.
*   **Environment Setup:** Python 3.8+ (Automated via `run_app.bat`).

## 3. Directory Structure
```text
disease_prediction_project/
|-- app.py                  # Main Streamlit frontend application
|-- AI_CONTEXT.md           # This file (Architecture & logic overview)
|-- package_project.py      # Script to zip the project for sharing (excludes raw data)
|-- README.md               # Standard developer instructions
|-- requirements.txt        # Python dependencies
|-- run_app.bat             # Universal Windows launcher (creates venv, installs deps, runs app)
|-- datasets/               # Consolidated data storage
|   |-- images/             # Image data (train/test folders for the CNN)
|   |-- tabular/            # Tabular data (breast cancer, kidney disease, heart disease CSVs)
|   |-- metadata/           # Miscellaneous CSVs and ReadMe files
|   `-- raw_archives/       # Large, unextracted .zip files
|-- model/                  # Saved models & dynamically generated metadata
|   |-- clinical/           # Scikit-learn .joblib models & .json metadata for tabular datasets
|   |-- hybrid_model.h5     # The compiled Keras model for image prediction
|   `-- image_model_metadata.json
`-- src/                    # Backend source code
    |-- model.py            # Keras hybrid architecture definition
    |-- preprocess.py       # Image loading and augmentation pipelines (tf.data)
    |-- tabular.py          # Scikit-learn pipelines & Custom XGBoost wrapper
    |-- train.py            # Training script for the Image model
    `-- train_tabular.py    # Training script for the Clinical/Tabular models
```

## 4. Architectural Deep Dive

### A. The Image Pipeline (`src/model.py`, `src/train.py`, `src/preprocess.py`)
*   **Architecture:** A Custom Hybrid Neural Network. It uses Conv2D and MaxPooling2D layers for feature extraction, combined with standard Dense layers (Artificial Neural Network) at the end.
*   **Adaptability:** `src/model.py` dynamically adjusts its final layer to use `sigmoid` for binary classification or `softmax` for multi-class classification depending on the number of subfolders in `datasets/images/train/`.
*   **App Integration:** `app.py` loads the image model (`hybrid_model.h5`), resizes the uploaded image to 128x128, and outputs the confidence score.

### B. The Clinical (Tabular) Pipeline (`src/tabular.py`, `src/train_tabular.py`)
*   **Architecture:** An ensemble of standard machine learning models.
*   **Pipeline Generation:** `src/tabular.py` utilizes Scikit-Learn's `ColumnTransformer`. It automatically imputes missing values (median for numbers, most frequent for categories) and applies `StandardScaler` and `OneHotEncoder`.
*   **Models Trained:** When `src/train_tabular.py` is executed, it trains Random Forest, Gradient Boosting, Decision Tree, Logistic Regression, and XGBoost (via a custom `EncodedXGBClassifier` wrapper to handle string labels).
*   **App Integration (Crucial):** The Streamlit frontend (`app.py`) is decoupled from the specific datasets. It dynamically reads `.json` metadata files from `model/clinical/` and uses them to automatically generate Streamlit input widgets (`st.number_input`, `st.selectbox`, `st.text_input`) based on the features the model was trained on. 

## 5. Instructions for Future AI Modification
*   **Adding a new Image Dataset:** Create new class folders in `datasets/images/train/` and `datasets/images/test/`, then run `python -m src.train`.
*   **Adding a new Tabular Dataset:** 
    1. Place the `.csv` in a new folder under `datasets/tabular/`.
    2. Add a `load_my_new_data()` function in `src/train_tabular.py`.
    3. Add that function to the `datasets` list in `train_all_tabular_models()`.
    4. Run `python -m src.train_tabular`. **Do not modify `app.py`**; the UI will dynamically render the new dataset automatically.
*   **Packaging:** Do not include `datasets/raw_archives/` or `datasets/images/` when packaging for production to keep file sizes small. Use `python package_project.py`.
