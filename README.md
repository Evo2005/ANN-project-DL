# ANN Diabetes Classification Project

This is a course project that uses artificial neural networks (ANNs) to classify a diabetes-related label from health-survey data. The repository contains the notebook, its results, a detailed report, the papers and course PDFs, and instructions for running the work in Google Colab.

## Repository contents

- `ANN_DL_updated.ipynb` — the latest notebook, including data preparation, three ANN experiments, saved outputs, training curves, ROC curves, test metrics, and TP/TN/FP/FN counts.
- `requirements.txt` — Python packages used by the notebook.
- `report/ANN_Diabetes_Project_Report.pdf` — the detailed report. It explains the papers, dataset, field meanings, preprocessing, models, optimizer, results, and limitations.
- `report/ANN_Diabetes_Project_Report.docx` — editable copy of the report.
- `references/Selected_Paper.pdf` — the full open-access selected paper by Babel et al. (2026).
- `references/Selected_Paper.md` — its citation and official article links.
- `docs/Deep_Learning_Cover_Sheet.pdf` — the course cover sheet. Complete the applicable student, paper, and team details and signatures before submission. Leave the grading area for the instructor.
- `docs/DL_Project_Guidelines.pdf` — the course instructions. Use these to check submission and presentation requirements; the PDF is an instruction document, not a project result.

The second related article by Rashidian et al. (2019) is linked below; its full text is available from PubMed Central. It is not included as a PDF in this repository.

## Project goal

The notebook predicts `Diabetes_binary` from 21 health indicators. It compares a small ANN baseline, a wider one-hidden-layer MLP, and the same wider MLP with dropout. The main question is whether increasing the hidden layer from 32 to 128 units or adding dropout changes performance on this dataset and split.

This is a learning experiment, not a medical diagnostic system. The target comes from survey-derived labels, and the results should not be used to make decisions about a person’s health.

## Dataset

The notebook downloads Alex Teboul’s Diabetes Health Indicators dataset through KaggleHub and selects `diabetes_binary_5050split_health_indicators_BRFSS2015.csv`. This prepared file is derived from the CDC’s 2015 Behavioral Risk Factor Surveillance System (BRFSS).

- 70,692 records and 22 columns: 21 input features plus the target.
- 35,346 records belong to each target class in this balanced file.
- `Diabetes_binary = 0` means no diabetes.
- `Diabetes_binary = 1` means prediabetes or diabetes. The binary label does not separate those two groups.
- The notebook reports no missing values in the selected file.
- The 50/50 balance is a property of the prepared file, not the real-world rate of diabetes.

The CSV is downloaded when the notebook runs; it is not stored in this repository. See the [Kaggle dataset page](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset) and the [official CDC 2015 BRFSS codebook](https://www.cdc.gov/brfss/annual_data/2015/pdf/codebook15_llcp.pdf).

### Field meanings and codes

The values below describe the prepared dataset. Binary columns use 0/1. Age, education, income, and general health are ordered categories; they are not exact measurements. The notebook scales the 21 input columns before training, so the ANN receives standardized values. It does not scale the target.

| Column | Values in the prepared file | Meaning |
|---|---|---|
| `Diabetes_binary` (target) | 0 = no diabetes; 1 = prediabetes or diabetes | Survey-derived class to predict; the positive class combines prediabetes and diabetes. |
| `HighBP` | 0 = no; 1 = yes | Respondent reported high blood pressure. |
| `HighChol` | 0 = no; 1 = yes | Respondent reported high cholesterol. |
| `CholCheck` | 0 = no; 1 = yes | Cholesterol was checked within the past five years. |
| `BMI` | Numeric value | Body mass index in kg/m², as supplied in the prepared file. |
| `Smoker` | 0 = no; 1 = yes | Whether the respondent had smoked at least 100 cigarettes in their lifetime; this does not mean they currently smoke. |
| `Stroke` | 0 = no; 1 = yes | Respondent reported ever being told they had a stroke. |
| `HeartDiseaseorAttack` | 0 = no; 1 = yes | Respondent reported coronary heart disease or a heart attack. |
| `PhysActivity` | 0 = no; 1 = yes | Any physical activity outside work during the past 30 days. |
| `Fruits` | 0 = less than daily; 1 = daily or more | Fruit consumption frequency. |
| `Veggies` | 0 = less than daily; 1 = daily or more | Vegetable consumption frequency. |
| `HvyAlcoholConsump` | 0 = no; 1 = yes | More than 14 drinks per week for adult men or more than 7 for adult women. |
| `AnyHealthcare` | 0 = no; 1 = yes | Any health coverage, including insurance or prepaid plans. |
| `NoDocbcCost` | 0 = no; 1 = yes | Cost prevented seeing a doctor when needed in the past 12 months. |
| `GenHlth` | 1 = excellent; 2 = very good; 3 = good; 4 = fair; 5 = poor | Self-rated general health; higher values mean worse health. |
| `MentHlth` | 0–30 days | Days in the past 30 when mental health was not good; 0 means none. |
| `PhysHlth` | 0–30 days | Days in the past 30 when physical health was not good; 0 means none. |
| `DiffWalk` | 0 = no; 1 = yes | Serious difficulty walking or climbing stairs. |
| `Sex` | 0 = female; 1 = male | Sex category as encoded in the prepared file. |
| `Age` | 1 = 18–24; 2 = 25–29; 3 = 30–34; 4 = 35–39; 5 = 40–44; 6 = 45–49; 7 = 50–54; 8 = 55–59; 9 = 60–64; 10 = 65–69; 11 = 70–74; 12 = 75–79; 13 = 80+ | Five-year age category, not exact age in years. |
| `Education` | 1 = never attended/only kindergarten; 2 = grades 1–8; 3 = grades 9–11; 4 = high-school graduate/GED; 5 = some college or technical school; 6 = college graduate | Highest completed education category. |
| `Income` | 1 = under $10,000; 2 = $10,000–<$15,000; 3 = $15,000–<$20,000; 4 = $20,000–<$25,000; 5 = $25,000–<$35,000; 6 = $35,000–<$50,000; 7 = $50,000–<$75,000; 8 = $75,000 or more | Annual household-income bracket, not an exact income amount. |

## Data preparation and row order

The notebook reads the CSV in its stored order. It does not sort rows by age, target, BMI, or another field. `train_test_split` shuffles rows by default and uses stratification to preserve the near-equal class proportions. With `random_state=42`, the first split sets aside 20% for testing; the remaining 80% is split into 75% training and 25% validation. The final shares are 60% training, 20% validation, and 20% test:

| Split | Records | Share |
|---|---:|---:|
| Training | 42,414 | 60% |
| Validation | 14,139 | 20% |
| Test | 14,139 | 20% |

The notebook fits `StandardScaler` on the training features only, then applies those learned means and standard deviations to validation and test features. This avoids using held-out data to fit the scaler. It does not one-hot encode the binary or ordered category fields. Keras also shuffles training rows during `model.fit` by default. Feature columns keep the order in the CSV after `Diabetes_binary` is removed.

## Project models and training

All three models use the same 21 inputs, one sigmoid output, Adam optimizer, binary cross-entropy loss, 10 epochs, batch size 64, and the same data split. Adam updates the model weights based on the gradients from each mini-batch; the notebook uses Keras’s default learning rate of 0.001. It does not search for a better learning rate, compare Adam with another optimizer, or use early stopping or a learning-rate scheduler.

| Project model | Architecture | Runs |
|---|---|---|
| Simple ANN baseline | 21 → Dense(32, ReLU) → Dense(1, sigmoid); 737 trainable parameters | One run, seed 42 |
| Paper-style MLP | 21 → Dense(128, ReLU) → Dense(1, sigmoid); 2,945 trainable parameters | Three runs, seeds 42, 43, 44 |
| Dropout MLP | 21 → Dense(128, ReLU) → Dropout(0.30) → Dense(1, sigmoid); 2,945 trainable parameters | Three runs, seeds 42, 43, 44 |

The baseline is still an ANN; it is not logistic regression or a random forest. “Paper-style” is just the notebook’s name for the 128-unit MLP. That model is not the architecture from the selected paper. Dropout randomly sets 30% of hidden activations to zero during training and is inactive at prediction time. It adds no trainable weights.

The baseline was trained once, while the 128-unit and dropout models were each trained three times. Their reported test metrics and confusion counts are averages across those three runs. A fractional average count does not mean a fraction of a person. The notebook compares validation F1 for the two three-run groups: the 128-unit MLP mean is 0.76221 and the dropout mean is 0.76372, a small difference of about 0.00151.

## Held-out test results

The classification threshold for the confusion counts is 0.5. Class 1 is the combined prediabetes-or-diabetes label.

| Model | Accuracy | Class 0 precision / recall / F1 | Class 1 precision / recall / F1 | ROC-AUC |
|---|---:|---|---|---:|
| Simple ANN baseline | 0.753 | 0.787 / 0.694 / 0.738 | 0.727 / 0.812 / 0.767 | 0.830 |
| Paper-style MLP, 3-run mean | 0.749 | 0.774 / 0.705 / 0.738 | 0.729 / 0.794 / 0.760 | 0.829 |
| Dropout MLP, 3-run mean | 0.752 | 0.778 / 0.704 / 0.739 | 0.730 / 0.799 / 0.763 | 0.830 |

The confusion-count averages are:

| Model | TP | TN | FP | FN |
|---|---:|---:|---:|---:|
| Simple ANN baseline, one run | 5,742 | 4,910 | 2,160 | 1,327 |
| Paper-style MLP, 3-run mean | 5,610.7 | 4,983.0 | 2,087.0 | 1,458.3 |
| Dropout MLP, 3-run mean | 5,647.0 | 4,980.3 | 2,089.7 | 1,422.0 |

The ROC curves are close, with AUC values around 0.83. The baseline has the highest reported test accuracy and class-1 F1. The dropout model is slightly higher than the 128-unit model on several positive-class measures, while the 128-unit model has fewer average false positives. The differences are small; there is no single clear winner on every measure. These results describe this dataset and split only.

## Papers and how they relate to this project

### Selected paper: Babel et al. (2026)

Babel et al., [“Few-Shot Transfer Learning for Diabetes Risk Prediction Across Global Populations”](https://www.mdpi.com/1648-9144/62/1/7), ask whether a model trained in one population can be adapted to another using only a small number of labeled examples.

- **Data:** Bangladesh community screening (5,288 records, collected 2021–2024), Iraq laboratory data (662 records, with 596 in the paper’s descriptive table after listwise deletion), and the Pima Indian diabetes dataset (768 adult women).
- **Inputs:** four shared clinical features: age, BMI, mean arterial pressure, and blood glucose. For some records, MAP is derived from systolic and diastolic blood pressure.
- **Model:** 4 → 32 ReLU → 16 ReLU → 1 sigmoid. The authors train source models with Adam at learning rate 0.001, binary cross-entropy, 20 epochs, and batch size 32.
- **Transfer method:** six source-to-target directions, with 1%, 5%, 10%, or 20% of target labels used for fine-tuning. The paper also reports a 20% version with threshold tuning.
- **Evaluation:** AUROC, threshold-based classification metrics, Brier score, expected calibration error, McNemar tests, and SHAP explanations.
- **Examples of reported results:** Bangladesh → Pima has source-only F1 of 0.00 at a 0.5 threshold, detecting 0 of 268 diabetic test cases. With 20% target examples and threshold tuning, Bangladesh → Iraq AUROC rises from 0.77 to 0.91 and F1 from 0.40 to 0.65. Iraq → Pima AUROC rises from 0.65 to 0.78 and F1 from 0.26 to 0.31.

Our project shares the broad diabetes-classification topic and common ANN choices such as ReLU, sigmoid output, Adam, and binary cross-entropy. It does **not** use the paper’s cohorts, four-feature set, two-hidden-layer architecture, transfer learning, few-shot fine-tuning, threshold tuning, or SHAP analysis. It is related work, not a reproduction of the paper.

### Related paper: Rashidian et al. (2019)

Rashidian et al., [“Deep Learning on Electronic Health Records to Improve Disease Coding Accuracy”](https://pmc.ncbi.nlm.nih.gov/articles/PMC6568065/), study whether a neural network can help identify possible omissions or errors in inpatient disease coding. The diabetes task supports review of existing hospital records; it is not general-population diabetes screening.

- **Data:** inpatient Cerner HealthFacts records for adults aged 50 or older, with the main analysis at one hospital and additional analyses at other sites.
- **Inputs:** demographics, laboratory results, medications, and diagnosis history; the diabetes task begins with thousands of candidate features and retains hundreds after filtering and aggregation.
- **Model:** about 900 diabetes inputs and eight hidden tanh layers, with dropout and regularization. The study uses Adam and class-weighted mean squared error.
- **Reported diabetes results:** deep learning accuracy 87.12%, precision 75.93%, recall 84.60%, F1 80.04%, and ROC-AUC 91.53%; the paper also compares logistic regression and random forest.
- **Clinical review:** physicians reviewed selected model–coder disagreements. The review was small and selected, not a prospective clinical trial.

The project shares only the broad use of a neural network for a diabetes-related classification task and some common neural-network components. It does not use the hospital data, EHR features, eight-layer network, class weighting, or coding-review workflow. Its results cannot be compared directly with the paper’s because the task, data, population, and evaluation differ.

## Running the notebook in Google Colab

1. Upload `ANN_DL_updated.ipynb` to Google Colab or open it from the repository.
2. Use a runtime with internet access so KaggleHub can download the public dataset.
3. Run the cells from top to bottom. The notebook creates the split, trains the models, and displays or prints the results and plots.
4. If running outside Colab, install the packages listed in `requirements.txt` first.

## Limits and next steps

- The test data come from the same prepared balanced dataset. Evaluation on a representative external dataset is needed before drawing population-level conclusions.
- The baseline has one run, while the larger models use three. A more even comparison would run every architecture across the same seeds or use repeated cross-validation.
- The notebook does not report calibration, confidence intervals, subgroup performance, or external validation.
- The notebook does not compare optimizers or include a traditional machine-learning baseline.
- The fixed 0.5 threshold was not selected based on the cost of missed positives versus false alarms.
- The model is a course experiment and should not be used to diagnose people.
