# ANN Diabetes Classification Project

This repository contains the team's notebook, report, course documents, and the files needed to run the notebook in Google Colab.

## Files in this repository

- `ANN_DL_updated.ipynb` — the latest executed notebook. It contains the code and saved outputs for the baseline, 128-unit MLP, dropout model, plots, and test results.
- `requirements.txt` — Python packages used by the notebook: KaggleHub, Matplotlib, NumPy, pandas, scikit-learn, and TensorFlow.
- `report/ANN_Diabetes_Project_Report.pdf` — the current report draft with results, plots, paper summary, and a requirements checklist.
- `report/ANN_Diabetes_Project_Report.docx` — the editable copy of the report.
- `docs/Deep_Learning_Cover_Sheet.pdf` — the blank course cover sheet. Fill the paper title, row number and time when assigned, team details, and member IDs/names/signatures; the instructor can complete the grading area. The guide asks for the course and team number, but the form has no clear boxes for them, so ask where to add those details.
- `docs/DL_Project_Guidelines.pdf` — the course instructions for choosing the paper and dataset, implementation, report, GitHub repository, and presentation.
- `references/Selected_Paper.pdf` — the selected research paper used for the project.
- `references/Selected_Paper.md` — its citation and official links.

## Dataset

The notebook downloads the Diabetes Health Indicators dataset using KaggleHub. It expects this file:

`diabetes_binary_5050split_health_indicators_BRFSS2015.csv`

Dataset page: <https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset>

The dataset itself is not stored in this repository; the notebook downloads it when run.

## Run in Google Colab

1. Upload `ANN_DL_updated.ipynb` to Google Colab, or open it from the GitHub repository.
2. Run the notebook cells from top to bottom. The first data cell downloads the dataset through KaggleHub.
3. The notebook prints the split sizes and model results and displays the training curves.

If you run the notebook outside Colab, install the packages in `requirements.txt` first.

## Current project status

This package is ready for review, but the project still has items to resolve before submission:

- The selected paper uses a 32/16 two-hidden-layer MLP and cross-population few-shot transfer. The notebook uses a single 128-unit hidden layer and does not perform transfer learning. The BRFSS dataset also lacks the paper's mean arterial pressure and plasma glucose features.
- Test ROC-AUC is not included in the notebook results yet.
- Confirm that the dataset was not already used in your class section. The guide lists it as an ANN project idea, but also says not to reuse section datasets.
- Fill in the real team contributions, complete and sign the cover sheet, prepare the presentation, and finish the GitHub README and member commits.
- The guide says teams have 6–7 students, while the cover sheet has six member rows. Add a continuation row if the team has seven members.

The report labels these points as incomplete; it does not claim that the notebook reproduces the paper.
