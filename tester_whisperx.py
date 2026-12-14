"""WhisperX complet sur CPU : VAD, transcription faster-whisper par lots, alignement wav2vec2."""
import argparse
from pathlib import Path
import tempfile
from time import perf_counter

from compare_3_modes import TAUX, heure
from outils_whisperx import aligner, ecrire, lire_wav


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("wav", type=Path, help="WAV mono 16 kHz créé par extraire_audio.py")
    p.add_argument("--origine-film", type=heure, default=0, help="Heure du film au début du WAV")
    p.add_argument("--modele", required=True, help="Dossier local d'un modèle faster-whisper (CTranslate2)")
    p.add_argument("--langue", default="es")
    p.add_argument("--lot", type=int, default=8, help="Taille des lots de transcription")
    p.add_argument("--vad", choices=["pyannote", "silero"], default="pyannote")
    p.add_argument("--modele-alignement", help="Nom Hugging Face ou dossier local du modèle wav2vec2")
    args = p.parse_args()
    import whisperx

    audio = lire_wav(args.wav)
    duree = len(audio) / TAUX
    t = perf_counter()
    modele = whisperx.load_model(args.modele, "cpu", compute_type="int8", language=args.langue,
                                 vad_method=args.vad)
    chargement = perf_counter() - t
    t = perf_counter()
    brut = modele.transcribe(audio, batch_size=args.lot, language=args.langue)["segments"]
    transcription = perf_counter() - t
    t = perf_counter()
    alignes = aligner(brut, audio, args.langue, modele_alignement=args.modele_alignement)
    alignement = perf_counter() - t

    dossier = Path(tempfile.mkdtemp(prefix="whisperx_", dir=Path.cwd()))
    ecrire(dossier, "whisperx_brut", brut, args.origine_film, duree)
    chemin = ecrire(dossier, "whisperx_aligne", alignes, args.origine_film, duree)
    print(f"Chargement : {chargement:.2f} s · Transcription : {transcription:.2f} s · "
          f"Alignement : {alignement:.2f} s · Total : {chargement + transcription + alignement:.2f} s")
    print(f"SRT : {chemin}")


if __name__ == "__main__":
    main()
