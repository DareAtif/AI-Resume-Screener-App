import streamlit as st
import pickle
import PyPDF2

st.set_page_config(page_title="AI Resume Screener",page_icon = "📄")

# Load trained model & vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl","rb"))


st.title("AI Resume Screener")
st.write("Upload a resume and Let AI predict the best job Role")

# function to extract text from PDF

def extract_text(pdf_file):
    reader = PyPDF2.PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        if page.extract_text():
            text += page.extract_text()
    return text

# upload resume
uploaded_file = st.file_uploader("Upload Resume (PDF)",type=['pdf'])

if uploaded_file is not None:
    st.info ("Processing resume.........")

    resume_text = extract_text(uploaded_file)

    if resume_text.strip() == "":
        st.error("Could not extract text from resume.")
    else:
        # Convert text to vector
        vec = vectorizer.transform([resume_text])

        # Predict role

        prediction = model.predict(vec)[0]
        probs = model.predict_proba(vec).max() * 100

        st.success(f"predicted Role: **{prediction}**")
        st.write(f"Match Confidence: **{probs:.2f}%**")
        # Show extracted text (optional)
        with st.expander("See extracted Resume text"):
            st.write(resume_text)