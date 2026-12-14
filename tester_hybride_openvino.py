"""Étape 1 du test hybride : Whisper OpenVINO (GPU) par blocs de 30 s, segments sauvés en JSON.

L'alignement mot à mot se fait ensuite avec aligner_whisperx.py, dans l'environnement WhisperX.
"""
import argparse
import json
from pathlib import Path
import tempfile
from time import perf_counter

from compare_3_modes import (
    DOSSIER_MODELES, MODELES_OV, TAUX, Progression, extraire, heure, segments_openvino,
    srt, transcrire,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("media", type=Path, help="Film ou WAV local")
    p.add_argument("--debut", type=heure, default=0, help="Départ dans ce fichier, HH:MM:SS")
    p.add_argument("--duree", type=int, help="Nombre de secondes, jusqu’à la fin par défaut")
    p.add_argument("--origine-film", type=heure, default=0, help="Heure du film au début d’un WAV extrait")
    p.add_argument("--piste", type=int, default=0)
    p.add_argument("--langue", default="es")
    p.add_argument("--modele", type=Path, default=DOSSIER_MODELES / MODELES_OV["medium"])
    args = p.parse_args()
    if not args.media.is_file() or not args.modele.is_dir():
        p.error("Vérifie le chemin du média et celui du dossier du modèle OpenVINO.")

    import openvino as ov
    import openvino_genai as genai  # Avant l'initialisation du GPU (Intel Arc sous Windows).

    audio = extraire(args.media, args.debut, args.duree, args.piste)
    duree = len(audio) / TAUX
    origine = args.origine_film + args.debut
    t = perf_counter()
    pipe = genai.WhisperPipeline(str(args.modele), "GPU")
    chargement = perf_counter() - t

    def decoder(extrait):
        resultat = pipe.generate(extrait, language=f"<|{args.langue}|>", task="transcribe",
                                 return_timestamps=True)
        return segments_openvino(resultat)

    try:
        suivi = Progression("GPU", args.modele.name, origine, duree)
        segments = transcrire(decoder, audio, suivi)
        calcul = perf_counter() - suivi.debut_calcul
    finally:
        del pipe
        ov.shutdown()

    dossier = Path(tempfile.mkdtemp(prefix="hybride_", dir=Path.cwd()))
    donnees = {
        "media": str(args.media.resolve()), "debut": args.debut, "duree": duree,
        "origine": origine, "langue": args.langue, "modele": args.modele.name,
        "chargement_s": chargement, "transcription_s": calcul,
        "segments": [{"start": a, "end": b, "text": texte} for a, b, texte in segments],
    }
    (dossier / "segments_openvino.json").write_text(
        json.dumps(donnees, ensure_ascii=False, indent=2), encoding="utf-8")
    (dossier / "openvino_brut.srt").write_text(srt(segments, origine, duree), encoding="utf-8")
    print(f"Chargement : {chargement:.2f} s · Transcription : {calcul:.2f} s · {len(segments)} segments")
    print(f"Résultats : {dossier}")


if __name__ == "__main__":
    main()
