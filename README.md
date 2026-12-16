# CodeAlpha Credit Scoring Model

## Project Overview
This project is developed as part of the CodeAlpha Machine Learning Internship. It predicts the credit risk of loan applicants using the German Credit Dataset and a Random Forest classification model.

A Flask-based web application allows users to enter applicant information and receive a credit risk prediction.

## Technologies Used
- Python
- Flask
- Pandas
- NumPy
- Scikit-learn
- HTML
- CSS
- Machine Learning (Random Forest)

## Dataset
The project uses the German Credit Dataset (`german.data`), which contains information about loan applicants, including their credit history, loan amount, employment status, age, and other financial details.

The target variable classifies applicants into:
- Good Credit Risk
- Bad Credit Risk

## Machine Learning Model
- Algorithm: Random Forest Classifier
- Type: Supervised Machine Learning
- Task: Binary Classification

## Installation and Setup

1. Clone the repository:

   `git clone YOUR_GITHUB_REPOSITORY_URL`

2. Navigate to the project folder:

   `cd CodeAlpha_Credit_Scoring`

3. Create and activate a virtual environment:

   `python3 -m venv .venv`

   `source .venv/bin/activate`

4. Install the required libraries:

   `pip install -r requirements.txt`

5. Make sure `german.data` is placed in the project folder.

6. Run the Flask application:

   `python app.py`

7. Open the following URL in your browser:

   http://127.0.0.1:5001

## Project Structure

- `app.py` – Flask application
- `german.data` – German Credit Dataset
- `requirements.txt` – Project dependencies
- `templates/` – HTML templates
- `static/` – CSS and other static files

## Internship
Developed as part of the **CodeAlpha Machine Learning Internship**.

## Author
Alina Usman
