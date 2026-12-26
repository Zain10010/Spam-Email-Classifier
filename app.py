"""Streamlit interface for the improved spam classifier."""
from pathlib import Path
import joblib
import streamlit as st

MODEL_PATH = Path("models/spam_classifier.joblib")

st.set_page_config(page_title="Smart Spam Detector", page_icon="🛡️", layout="centered")
st.title("🛡️ Smart Email Spam Detector")
st.write("Analyze an email's sender, subject and content for spam-like patterns.")

@st.cache_resource
def load_artifact():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)

artifact = load_artifact()

if artifact is None:
    st.warning("Trained model not found. Open the project folder and run `python train.py` first.")
    st.stop()

# Support the new saved artifact format.
if isinstance(artifact, dict) and "model" in artifact:
    model = artifact["model"]
    threshold = float(artifact.get("threshold", 0.5))
    training_data = artifact.get("training_data", "Unknown")
else:
    # Compatibility with the original project model.
    model = artifact
    threshold = 0.5
    training_data = "Older model"

with st.expander("How this detector works"):
    st.write(
        "The model combines word-level and character-level TF-IDF features "
        "with Logistic Regression. It estimates the probability that the "
        "message is spam and compares it with a threshold selected on validation data."
    )
    st.caption(f"Training data: {training_data}")

sender = st.text_input("Sender email (optional)", placeholder="offers@example.com")
subject = st.text_input("Email subject", placeholder="You have won a free gift!")
body = st.text_area(
    "Email body",
    placeholder="Paste the complete email content here...",
    height=220
)

with st.expander("Advanced: paste full email headers or additional text"):
    extra = st.text_area("Additional email text", height=100)

if st.button("Analyze email", type="primary", use_container_width=True):
    if not (sender.strip() or subject.strip() or body.strip() or extra.strip()):
        st.error("Please enter at least some email content.")
    else:
        combined = (
            f"From: {sender}\nSubject: {subject}\n"
            f"{body}\n{extra}"
        ).strip()
        spam_probability = float(model.predict_proba([combined])[0][1])
        is_spam = spam_probability >= threshold
        confidence = (spam_probability if is_spam else 1 - spam_probability) * 100

        st.divider()
        if is_spam:
            st.error("🚨 Likely SPAM")
        else:
            st.success("✅ Likely NOT SPAM")

        st.metric("Model confidence for this prediction", f"{confidence:.1f}%")
        st.progress(max(0.0, min(1.0, confidence / 100)))
        st.caption(
            f"Estimated spam probability: {spam_probability * 100:.1f}% · "
            f"Decision threshold: {threshold:.2f}"
        )

        if 0.40 <= spam_probability <= 0.60:
            st.warning(
                "This message is near the model's decision boundary. "
                "Review the sender, links and attachments manually."
            )
        st.info(
            "This is a machine-learning estimate, not a guarantee. "
            "Do not open unexpected links or attachments based only on this result."
        )

st.caption(
    "For real-world email filtering, train with a representative, labeled email dataset. "
    "The bundled UCI dataset contains SMS messages, not full emails."
)
