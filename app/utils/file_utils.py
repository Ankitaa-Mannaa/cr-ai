import pytesseract
from PIL import Image
import speech_recognition as sr
import moviepy.editor as mp

# OCR for images
def extract_text_from_image(path: str) -> str:
    img = Image.open(path)
    return pytesseract.image_to_string(img)

# ASR for audio
def extract_text_from_audio(path: str) -> str:
    recognizer = sr.Recognizer()
    with sr.AudioFile(path) as source:
        audio = recognizer.record(source)
    return recognizer.recognize_google(audio)

# Video → audio → transcript
def extract_text_from_video(path: str) -> str:
    clip = mp.VideoFileClip(path)
    audio_path = "temp_audio.wav"
    clip.audio.write_audiofile(audio_path)
    return extract_text_from_audio(audio_path)
