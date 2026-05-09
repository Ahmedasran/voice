import streamlit as st
import whisper
import tempfile
from transformers import pipeline

# Page Config
st.set_page_config(
    page_title="Voice AI Assistant",
    page_icon="🎤",
    layout="centered"
)

# CSS
st.markdown("""
<style>

.main {
    background-color: #0E1117;
}

h1 {
    text-align: center;
    color: white;
}

.result-box {
    background-color: #161B22;
    padding: 20px;
    border-radius: 12px;
    margin-top: 20px;
}

</style>
""", unsafe_allow_html=True)

# Load Models
whisper_model = whisper.load_model("base")

sentiment_model = pipeline(
    "text-classification",
    model="cardiffnlp/twitter-roberta-base-sentiment"
)

# Label Mapping
labels = {
    "LABEL_0": "Negative 😠",
    "LABEL_1": "Neutral 😐",
    "LABEL_2": "Positive 😊"
}

# Title
st.title("🎤 Voice AI Assistant")

st.write("Upload a voice recording and let AI analyze it.")

# Upload Audio
audio_file = st.file_uploader(
    "Upload Audio File",
    type=["mp3", "wav", "m4a"]
)

if audio_file is not None:

    st.audio(audio_file)

    # Save temp file
    with tempfile.NamedTemporaryFile(delete=False) as tmp_file:
        tmp_file.write(audio_file.read())
        temp_audio_path = tmp_file.name

    with st.spinner("Transcribing audio..."):

        # Speech to Text
        transcription = whisper_model.transcribe(temp_audio_path)

        text = transcription["text"]

    st.subheader("Transcribed Text")

    st.markdown(
        f"""
        <div class="result-box">
            {text}
        </div>
        """,
        unsafe_allow_html=True
    )

    # Sentiment Analysis
    result = sentiment_model(text)

    sentiment = labels[result[0]["label"]]
    score = result[0]["score"]

    st.subheader("Sentiment Analysis")

    st.markdown(
        f"""
        <div class="result-box">
            <h2>{sentiment}</h2>
            <h3>Confidence: {score:.2%}</h3>
        </div>
        """,
        unsafe_allow_html=True
    )