# AI-Based Data Management

A simple Python project that uses machine learning to automatically manage and clean datasets.

## Features
| Step | Technique |
|------|-----------|
| Data profiling | pandas summary (types, missing, duplicates) |
| Cleaning | whitespace fix, duplicate removal |
| Missing numeric values | **KNN Imputer** (AI/ML) |
| Missing text values | most-frequent value |
| Outlier detection | **Isolation Forest** (AI/ML) |
| Auto grouping | **K-Means clustering** (AI/ML) |

## Setup
```bash
pip install -r requirements.txt
python generate_sample_data.py      # creates data/sample_customers.csv
```

## Run
**Web app**
```bash
python app.py        # open http://127.0.0.1:5000 and upload a CSV
```
**Command line**
```bash
python cli.py data/sample_customers.csv -k 3
```
**Test**
```bash
python tests/test_pipeline.py
```

## Structure
```
data_manager.py   core AI + cleaning logic
app.py            Flask web interface
cli.py            command-line interface
templates/        HTML pages
tests/            unit test
```
Output: cleaned CSV with two extra columns `is_outlier` and `cluster`.
