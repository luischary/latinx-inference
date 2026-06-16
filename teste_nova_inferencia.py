import torchaudio
import torch
from models.latinx.inference import LatinX

textos = [
    "Eu estou com a doença da vaca louca",
    "I think I have mad cow disease",
    "yo creo que tengo la enfermedad de la vaca loca",
    "Je suis atteint de la maladie de la vache folle",
]
langs = ["pt", "en", "es", "fr"]

if __name__ == "__main__":
    model = LatinX(device="cuda" if torch.cuda.is_available() else "cpu")
    audios = model.generate(
        textos,
        langs,
        cond_audio_path="/media/luis/BIGEST/backup/Downloads/minha_voz_demo.mp3",
    )
    for i, audio in enumerate(audios):
        torchaudio.save(f"teste_inferencia_final/output_{i}.mp3", audio, 16000)
