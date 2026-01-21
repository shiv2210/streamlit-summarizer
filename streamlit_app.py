import streamlit as st
from transformers import pipeline

st.set_page_config(page_title="Text Summariser")

@st.cache_resource
def load_model():
    return pipeline(
        "summarization",
        model="sshleifer/distilbart-cnn-12-6"
    )

summarizer = load_model()

st.title("Text Summariser")

text = st.text_area("Enter text", height=200)

if st.button("Summarize"):
    if text.strip() == "":
        st.warning("Enter some text.")
    else:
        summary = summarizer(
            text,
            max_length=130,
            min_length=30,
            do_sample=False
        )
        st.subheader("Summary")
        st.write(summary[0]["summary_text"])
