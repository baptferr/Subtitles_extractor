"""Fonctions communes aux tests WhisperX (à lancer avec l'environnement où WhisperX est installé)."""
import json
from pathlib import Path
import wave

import numpy as np

from compare_3_modes import TAUX, srt


def lire_wav(chemin):
    """WAV mono 16 kHz PCM 16 bits, comme ceux d'extraire_audio.py, en float32."""
    with wave.open(str(chemin), "rb") as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, TAUX):
            raise ValueError("Attendu : WAV mono, 16 bits, 16 kHz (voir extraire_audio.py).")
        brut = wav.readframes(wav.getnframes())
    return np.frombuffer(brut, dtype="<i2").astype(np.float32) / 32768.0


def aligner(segments, audio, langue, appareil="cpu", modele_alignement=None):
    """segments : liste de dict start/end/text, temps relatifs à l'audio."""
    import whisperx

    modele, meta = whisperx.load_align_model(language_code=langue, device=appareil,
                                             model_name=modele_alignement)
    resultat = whisperx.align(segments, modele, meta, audio, appareil,
                              return_char_alignments=False)
    return resultat["segments"]


def ecrire(dossier, nom, segments, origine, duree):
    """Sauve le JSON complet (avec les mots) et le SRT en temps du film."""
    (dossier / f"{nom}.json").write_text(json.dumps(segments, ensure_ascii=False, indent=2,
                                                    default=float), encoding="utf-8")
    triplets = [(s["start"], s["end"], s["text"]) for s in segments
                if s.get("start") is not None and s.get("end") is not None]
    (dossier / f"{nom}.srt").write_text(srt(triplets, origine, duree), encoding="utf-8")
    return Path(dossier / f"{nom}.srt")
