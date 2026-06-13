import torchaudio
import torch
from models.latinx.inference import LatinX

textos = ["Eu estou com a doença da vaca louca"]
langs = ["pt"]

if __name__ == "__main__":
    model = LatinX(device="cuda" if torch.cuda.is_available() else "cpu")
    audios = model.generate(
        textos,
        langs,
        # cond_audio_path="/media/luis/BIGEST/backup/Downloads/minha_voz_demo.mp3",
    )
    torchaudio.save("teste_inferencia_final/output.mp3", audios[0], 16000)
