# Smart Email Spam Detector (Improved)

A beginner-friendly NLP project using TF-IDF word and character features with
Logistic Regression and a Streamlit interface.

## What's improved?
- Word n-grams (single words and two-word phrases).
- Character n-grams to help recognize obfuscated or misspelled spam terms.
- Logistic Regression with class balancing.
- A validation-selected decision threshold.
- Independent test evaluation with accuracy, spam precision, spam recall,
  F1-score, classification report and confusion matrix.
- Streamlit form with sender, subject and body fields.
- Displays spam probability and warns when the result is close to the threshold.

## Important dataset limitation
By default, the script downloads the UCI SMS Spam Collection. It contains SMS
messages, not full email messages. It is suitable for learning and demonstration,
but it cannot make this a reliable production email security filter.

For meaningful email detection, supply a labeled email dataset as described below.
Use only datasets you are legally allowed to use, and remove private or personal
information before training.

## Optional: use a real email dataset
Create `data/emails.csv` with one of these formats:

### Format A
```csv
label,subject,body
spam,You won a prize,Click this link to claim...
ham,Meeting tomorrow,Can we meet at 10 AM?
```

### Format B
```csv
label,text
spam,"Subject: Prize. Click here to claim..."
ham,"Subject: Meeting. See you tomorrow."
```

Labels may be `spam` / `ham` or `1` / `0`. When `data/emails.csv` exists,
the training script uses it instead of downloading the SMS dataset.

Try to include a large, diverse collection of genuine spam and legitimate emails.
Keep a separate, representative test set when comparing models.

## Setup (Windows PowerShell)
```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Train
```powershell
.venv\Scripts\python.exe train.py
```

The trained artifact is saved to `models/spam_classifier.joblib`.

## Run the app
```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

## Metrics to understand
- **Precision:** Of messages predicted as spam, how many really are spam?
- **Recall:** Of all actual spam messages, how many did the model catch?
- **F1-score:** Balance between precision and recall.
- **Confusion matrix:** Shows correct and incorrect predictions.

Do not judge the model by accuracy alone. A high accuracy score can hide poor spam
detection, especially when the dataset contains many more legitimate messages.

## Security and deployment note
This is an educational classifier. It does not inspect URLs, attachments, sender
authentication (SPF/DKIM/DMARC), or malicious payloads. Do not automatically delete
or block important email based only on its prediction.
