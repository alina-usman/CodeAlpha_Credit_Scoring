# CreditLens – Credit Scoring Model

## Project Overview

CreditLens is a machine learning-based credit scoring web application developed as part of the **CodeAlpha Machine Learning Internship (Task 1)**.

The application predicts the credit risk of loan applicants using the German Credit Dataset and a Random Forest classification model.

It provides a user-friendly web interface where users can enter applicant details and receive a credit risk assessment along with a visual risk score.

## Features

- Credit risk prediction using Machine Learning.
- Random Forest classification model.
- Interactive Flask-based web application.
- Applicant information input form.
- Visual credit risk score and assessment.
- Model-based insights into important applicant features.

## Technologies Used

- Python
- Flask
- Pandas
- NumPy
- Scikit-learn
- HTML
- CSS
- JavaScript

## Dataset

This project uses the **German Credit Dataset**, which contains financial and personal information about loan applicants.

The dataset includes features such as:
- Checking account balance
- Credit history
- Loan amount
- Employment status
- Savings
- Age
- Loan duration

The target variable classifies applicants into two categories:
- Good Credit Risk
- Bad Credit Risk

## Machine Learning Model

- Algorithm: Random Forest Classifier
- Learning Type: Supervised Learning
- Problem Type: Binary Classification

## Project Structure

```text
CodeAlpha_Credit_Scoring/
│
├── app.py
├── german.data
├── requirements.txt
└── README.md
```

## Installation and Setup

**1. Clone the repository**

```bash
git clone https://github.com/alina-usman/CodeAlpha_Credit_Scoring.git
```

**2. Navigate to the project folder**

```bash
cd CodeAlpha_Credit_Scoring
```

**3. Create and activate a virtual environment**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**4. Install the required dependencies**

```bash
pip install -r requirements.txt
```

**5. Run the Flask application**

```bash
python app.py
```

**6. Open the application**

Visit the following address in your browser:

http://127.0.0.1:5001

## Internship

Developed as part of the **CodeAlpha Machine Learning Internship – Task 1: Credit Scoring Model**.

## Author

**Alina Usman**

GitHub: https://github.com/alina-usman
