import numpy as np
import pyttsx3
import sounddevice as sd
from faster_whisper import WhisperModel
from sentence_transformers import SentenceTransformer
import numpy as np

docs = [
    "3 bed 2 bath single family home in Austin TX, updated kitchen, large backyard, near downtown.",
    "2 bed condo in San Francisco CA with bay views, HOA 450 per month, walkable to transit.",
    "4 bed ranch style home in Phoenix AZ, large lot, quiet neighborhood, desert landscaping."
]

def speak(text: str) -> None:
    """Speak text and wait until execution completes."""
    engine = pyttsx3.init()
    engine.say(text)
    engine.runAndWait()


def transcribe_post_execution(
    model: WhisperModel,
    seconds: int = 5,
    sample_rate: int = 16000,
) -> str:
    """Record after prior execution finishes, then extract text in memory."""
    # Whisper expects mono 16 kHz audio as a 1D float32 NumPy array
    audio = sd.rec(
        int(seconds * sample_rate),
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
    )
    sd.wait()  # Wait until recording completes

    audio_1d = audio.squeeze()
    segments, _ = model.transcribe(audio_1d, beam_size=5)
    return " ".join(seg.text.strip() for seg in segments).strip()


def main() -> None:
    # Load once before speaking so transcription starts immediately after recording
    stt_model = WhisperModel("base", device="cpu", compute_type="int8")

    speak("Please speak your response now.")

    # Starts only after speak() finishes
    sales_pitch = transcribe_post_execution(stt_model, seconds=5, sample_rate=16000)
    print(extracted_text)

    model = SentenceTransformer("all-MiniLM-L6-v2")
    doc_embeddings = model.encode(docs)
    print(doc_embeddings) 
    
    important_pitch_elements = "location, connectivity, landmark proximity, RERA registration, approvals, possession date, construction status, developer track record, master plan, configuration, carpet area, super built-up area, floor plan, pricing, base price, all-inclusive cost, payment plan, down payment, home loan approval, amenities, clubhouse, parking, security, power backup, open green space, sustainability, rental yield, capital appreciation, ROI, resale value, maintenance charges, legal title, clear title, freehold, leasehold"
    query_embedding = model.encode([question])

    similarities = np.dot(doc_embeddings, query_embedding.T).flatten()
    print(similarities)
    top_idx = similarities.argmax()
    retrieved = docs[top_idx]

    print("Most relevant chunk:")
    print(retrieved)
    print("Pitch accuracy score:", round(similarities[top_idx], 3))

