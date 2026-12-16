"""Lecture de la piste audio d'un film (ou d'un WAV) en mono 16 kHz."""
import shutil
import subprocess

import numpy as np

TAUX = 16000  # Hz, la fréquence attendue par Whisper, Silero et wav2vec2


def ffmpeg():
    chemin = shutil.which("ffmpeg")
    if chemin:
        return chemin
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def duree_media(media):
    """Durée du fichier en secondes, lue dans le conteneur."""
    import av

    with av.open(str(media)) as conteneur:
        if conteneur.duration is None:
            raise ValueError("La durée est absente des métadonnées du fichier.")
        return conteneur.duration / av.time_base


def extraire(media, debut=0, duree=None, piste=0):
    """Audio float32 mono 16 kHz, de `debut` (s) pendant `duree` (s, jusqu'à la fin si None)."""
    limite = [] if duree is None else ["-t", str(duree)]
    commande = [ffmpeg(), "-nostdin", "-v", "error", "-ss", str(debut), "-i", str(media),
                *limite, "-map", f"0:a:{piste}", "-ac", "1", "-ar", str(TAUX), "-f", "f32le", "pipe:1"]
    proc = subprocess.run(commande, capture_output=True)
    if proc.returncode:
        raise ValueError(proc.stderr.decode(errors="replace").strip())
    audio = np.frombuffer(proc.stdout, dtype="<f4").copy()  # Modifiable : torch le demande.
    if not audio.size:
        raise ValueError("Extrait vide. Vérifie le début et la piste audio.")
    return audio
