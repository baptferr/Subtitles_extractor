"""Tester Whisper medium sur un passage en un seul appel à OpenVINO GenAI."""
import argparse
import json
from pathlib import Path
import tempfile
from time import perf_counter

from compare_3_modes import (
    DOSSIER_MODELES, MODELES_OV, TAUX, extraire, heure, segments_openvino, srt,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("media", type=Path, help="Film ou WAV local")
    parser.add_argument("--debut", type=heure, default=0, help="Position de lecture dans le média (HH:MM:SS)")
    parser.add_argument("--duree", type=int, help="Durée en secondes, jusqu’à la fin par défaut")
    parser.add_argument("--origine-film", type=heure, default=0,
                        help="Heure du film correspondant au début du média (pour un WAV extrait)")
    parser.add_argument("--piste", type=int, default=0)
    parser.add_argument("--langue", default="es")
    parser.add_argument("--modele", type=Path, default=DOSSIER_MODELES / MODELES_OV["medium"])
    args = parser.parse_args()
    if not args.media.is_file() or not args.modele.is_dir():
        parser.error("Vérifie le chemin du média et celui du dossier du modèle.")
    if args.piste < 0 or (args.duree is not None and args.duree <= 0):
        parser.error("La piste doit être positive ou nulle et la durée strictement positive.")

    audio = extraire(args.media, args.debut, args.duree, args.piste)
    import openvino as ov
    import openvino_genai as genai  # Avant toute initialisation du GPU sous Windows.

    print(f"GPU · {args.modele.name} · {len(audio)/TAUX:.2f} s d’audio", flush=True)
    t = perf_counter()
    pipe = genai.WhisperPipeline(str(args.modele), "GPU")
    print(f"Chargement : {perf_counter()-t:.2f} s. Transcription en cours…", flush=True)
    try:
        t = perf_counter()
        resultat = pipe.generate(audio, language=f"<|{args.langue}|>", task="transcribe",
                                 return_timestamps=True)
        secondes = perf_counter() - t
        segments = segments_openvino(resultat)
        dossier = Path(tempfile.mkdtemp(prefix="whisper_brut_", dir=Path.cwd()))
        brut = [{"start_ts": a, "end_ts": b, "text": texte} for a, b, texte in segments]
        (dossier / "segments_bruts.json").write_text(json.dumps(brut, ensure_ascii=False, indent=2),
                                                     encoding="utf-8")
        (dossier / "transcription.txt").write_text(str(resultat), encoding="utf-8")
        origine = args.origine_film + args.debut
        (dossier / "film.srt").write_text(srt(segments, origine, len(audio)/TAUX), encoding="utf-8")
        print(f"Transcription : {secondes:.2f} s · {len(segments)} segments\nRésultats : {dossier}")
        del resultat
    finally:
        del pipe
        ov.shutdown()


if __name__ == "__main__":
    main()
