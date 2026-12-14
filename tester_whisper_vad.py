"""Tester Silero VAD (CPU) avant un seul appel à Whisper OpenVINO (GPU)."""
import argparse
from bisect import bisect_left, bisect_right
import csv
from itertools import accumulate
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np

from compare_3_modes import (
    DOSSIER_MODELES, MODELES_OV, TAUX, decoder_fenetre, extraire, heure,
    segments_openvino, srt, stamp,
)


def detecter_parole(audio, seuil):
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    options = VadOptions(threshold=seuil, min_silence_duration_ms=2000,
                         min_speech_duration_ms=0, speech_pad_ms=400)
    plages = []
    for zone in get_speech_timestamps(audio, vad_options=options):
        debut = max(0, int(zone["start"]))
        fin = min(len(audio), int(zone["end"]))
        if fin <= debut:
            continue
        if plages and debut <= plages[-1][1]:
            plages[-1] = (plages[-1][0], max(plages[-1][1], fin))
        else:
            plages.append((debut, fin))
    return plages


def compacter(audio, plages):
    if len(plages) == 1:
        debut, fin = plages[0]
        return audio[debut:fin]
    return np.concatenate([audio[debut:fin] for debut, fin in plages])


def restaurer_temps(segments, plages):
    """Les bornes des plages sont des indices d’échantillons, la fin est exclusive."""
    fins_cumulees = list(accumulate(fin - debut for debut, fin in plages))
    resultat = []
    traverses = []
    for debut, fin, texte in segments:
        # decoder_fenetre a déjà borné les temps à la durée de l’audio compact.
        a, b = round(debut * TAUX), round(fin * TAUX)
        if b <= a:
            continue
        # Exactement au raccord : un début appartient à la plage suivante,
        # une fin appartient à la précédente. Le silence garde ainsi sa durée.
        i = bisect_right(fins_cumulees, a)
        j = bisect_left(fins_cumulees, b)
        debut_source = plages[i][1] - (fins_cumulees[i] - a)
        fin_source = plages[j][1] - (fins_cumulees[j] - b)
        resultat.append((debut_source / TAUX, fin_source / TAUX, texte))
        if i != j:
            traverses.append(len(resultat))
    return resultat, traverses


def ecrire_plages(chemin, plages, origine):
    with chemin.open("w", newline="", encoding="utf-8-sig") as fichier:
        tableau = csv.writer(fichier, delimiter=";")
        tableau.writerow(["Début film", "Fin film", "Durée conservée (s)"])
        for debut, fin in plages:
            tableau.writerow([stamp(round((origine + debut / TAUX) * 1000)),
                              stamp(round((origine + fin / TAUX) * 1000)),
                              f"{(fin - debut) / TAUX:.3f}"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("media", type=Path, help="Film ou WAV local")
    p.add_argument("--debut", type=heure, default=0, help="Départ dans ce fichier, HH:MM:SS")
    p.add_argument("--duree", type=int, help="Nombre de secondes, jusqu’à la fin par défaut")
    p.add_argument("--origine-film", type=heure, default=0, help="Heure du film au début d’un WAV extrait")
    p.add_argument("--piste", type=int, default=0)
    p.add_argument("--modele", type=Path, default=DOSSIER_MODELES / MODELES_OV["medium"])
    p.add_argument("--langue", default="es")
    p.add_argument("--seuil-vad", type=float, default=0.5, help="Seuil Silero (0 à 1 exclus, défaut 0.5)")
    args = p.parse_args()
    if not args.media.is_file() or not args.modele.is_dir():
        p.error("Vérifie le chemin du média et celui du dossier du modèle OpenVINO.")
    if not 0 < args.seuil_vad < 1:
        p.error("--seuil-vad doit être strictement compris entre 0 et 1.")
    if args.piste < 0 or (args.duree is not None and args.duree <= 0):
        p.error("La piste doit être positive ou nulle et la durée strictement positive.")

    import openvino as ov
    import openvino_genai as genai  # Avant l'initialisation du GPU (Intel Arc sous Windows).

    origine = args.origine_film + args.debut
    audio = extraire(args.media, args.debut, args.duree, args.piste)
    duree = len(audio) / TAUX
    print(f"GPU · {args.modele.name} · langue {args.langue} · seuil VAD {args.seuil_vad}", flush=True)
    print(f"{'Étape':<25} | {'Temps (s)':>9}", flush=True)
    t = perf_counter()
    plages = detecter_parole(audio, args.seuil_vad)
    parole = compacter(audio, plages) if plages else audio[:0]
    duree_vad = perf_counter() - t
    print(f"{'VAD et préparation':<25} | {duree_vad:9.2f}", flush=True)

    dossier = Path(tempfile.mkdtemp(prefix="whisper_vad_", dir=Path.cwd()))
    ecrire_plages(dossier / "plages_vad.csv", plages, origine)
    chemin_srt = dossier / "film_vad.srt"
    if not plages:
        chemin_srt.write_text("", encoding="utf-8")
        print(f"Aucune plage de parole détectée. SRT vide. Résultats : {dossier}")
        return

    t = perf_counter()
    pipe = genai.WhisperPipeline(str(args.modele), "GPU")
    print(f"{'Chargement Whisper':<25} | {perf_counter() - t:9.2f}", flush=True)

    def decoder(extrait):
        resultat = pipe.generate(extrait, language=f"<|{args.langue}|>", task="transcribe",
                                 return_timestamps=True)
        return segments_openvino(resultat)

    try:
        t = perf_counter()
        segments = decoder_fenetre(decoder, parole, 0, len(parole))
        resultat, traverses = restaurer_temps(segments, plages)
        secondes = perf_counter() - t
        print(f"{'Transcription et recalage':<25} | {secondes:9.2f}", flush=True)
        chemin_srt.write_text(srt(resultat, origine, duree), encoding="utf-8")
    finally:
        del pipe
        ov.shutdown()

    print(f"Audio envoyé à Whisper : {len(parole) / TAUX:.2f} s sur {duree:.2f} s "
          f"({100 * len(parole) / len(audio):.1f} %, {len(plages)} plages).")
    if traverses:
        print("Sous-titres traversant une coupure VAD (numéros SRT) :",
              ", ".join(map(str, traverses)))
    print(f"Résultats : {dossier}")


if __name__ == "__main__":
    main()
