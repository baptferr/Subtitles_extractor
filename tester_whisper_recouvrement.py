"""Tester des fenêtres audio chevauchantes avec Whisper OpenVINO sur GPU."""
import argparse
from pathlib import Path
import re
import tempfile
from time import perf_counter

from compare_3_modes import (
    DOSSIER_MODELES, MODELES_OV, TAUX, decoder_fenetre, duree_hms,
    extraire, heure, segments_openvino, srt, stamp,
)


def fenetres(total, longueur, contexte):
    """Indices d'échantillons : début envoyé, début à conserver, fin exclusive."""
    if not 0 <= contexte < longueur:
        raise ValueError("Le recouvrement doit être positif ou nul et inférieur à la fenêtre.")
    conserve = 0
    while conserve < total:
        debut = max(0, conserve - contexte)
        fin = min(debut + longueur, total)
        yield debut, conserve, fin
        conserve = fin


def ajouter_bloc(sortie, segments, raccord):
    """Les temps des deux listes sont déjà relatifs au même extrait."""
    for debut, fin, texte in segments:
        if fin <= raccord:
            continue
        if debut < raccord:
            # Deux versions d’une phrase peuvent se rencontrer à la frontière.
            # Retirer seulement les mots communs entre la fin de l’ancien texte
            # et le début du nouveau si leurs intervalles se chevauchent.
            if sortie and sortie[-1][1] > debut:
                a, b, precedent = sortie[-1]
                anciens = re.findall(r"\w+", precedent.casefold())
                marques = list(re.finditer(r"\w+", texte))
                nouveaux = [m.group().casefold() for m in marques]
                for n in range(min(len(anciens), len(nouveaux)), 0, -1):
                    if anciens[-n:] != nouveaux[:n]:
                        continue
                    if n == len(nouveaux):
                        sortie[-1] = (a, max(b, fin), precedent)
                        texte = ""
                    else:
                        texte = texte[marques[n-1].end():].lstrip(" \t,;:.!?…–—-")
                    break
            debut = raccord
        if texte:
            sortie.append((debut, fin, texte))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("media", type=Path, help="Film ou WAV local")
    p.add_argument("--debut", type=heure, default=0, help="Départ dans le fichier, HH:MM:SS")
    p.add_argument("--duree", type=int, help="Secondes à extraire, jusqu’à la fin par défaut")
    p.add_argument("--origine-film", type=heure, default=0, help="Heure du film au début du WAV")
    p.add_argument("--fenetre", type=int, default=240, help="Durée totale par appel, en secondes")
    p.add_argument("--recouvrement", type=int, default=60, help="Secondes de contexte par raccord")
    p.add_argument("--piste", type=int, default=0)
    p.add_argument("--langue", default="es")
    p.add_argument("--modele", type=Path, default=DOSSIER_MODELES / MODELES_OV["medium"])
    args = p.parse_args()
    if not args.media.is_file() or not args.modele.is_dir():
        p.error("Vérifie le chemin du média et le dossier du modèle.")
    if not 0 <= args.recouvrement < args.fenetre:
        p.error("Il faut 0 ≤ recouvrement < fenêtre.")
    if args.piste < 0 or (args.duree is not None and args.duree <= 0):
        p.error("La piste doit être positive ou nulle et la durée strictement positive.")

    audio = extraire(args.media, args.debut, args.duree, args.piste)
    total = len(audio)
    origine = args.origine_film + args.debut
    import openvino as ov
    import openvino_genai as genai  # Avant l'initialisation du GPU sous Windows.

    print(f"GPU · {args.modele.name} · fenêtre {args.fenetre} s · recouvrement {args.recouvrement} s",
          flush=True)
    t = perf_counter()
    pipe = genai.WhisperPipeline(str(args.modele), "GPU")
    print(f"Chargement : {perf_counter()-t:.2f} s", flush=True)

    def decoder(extrait):
        resultat = pipe.generate(extrait, language=f"<|{args.langue}|>", task="transcribe",
                                 return_timestamps=True)
        return segments_openvino(resultat)

    def horloge(indice):
        return stamp(round((origine + indice / TAUX) * 1000))

    try:
        sortie = []
        envoyes = 0
        print("Bloc | Début envoyé | Début gardé  | Fin film     | Avanc. | Calcul (s) |   Écoulé |  Restant", flush=True)
        t = perf_counter()
        for i, (debut, garde, fin) in enumerate(
            fenetres(total, args.fenetre * TAUX, args.recouvrement * TAUX), 1
        ):
            t_bloc = perf_counter()
            segments = decoder_fenetre(decoder, audio, debut, fin)
            ajouter_bloc(sortie, segments, garde / TAUX)
            calcul = perf_counter() - t_bloc
            envoyes += fin - debut
            ecoule = perf_counter() - t
            restant = ecoule * (total - fin) / fin
            print(f"{i:4} | {horloge(debut)} | {horloge(garde)} | {horloge(fin)} | {fin/total:6.1%} | "
                  f"{calcul:10.2f} | {duree_hms(ecoule)} | {duree_hms(restant)}", flush=True)
        secondes = perf_counter() - t
    finally:
        del pipe
        ov.shutdown()

    dossier = Path(tempfile.mkdtemp(prefix="whisper_recouvrement_", dir=Path.cwd()))
    chemin = dossier / f"{args.media.stem}.GPU.{args.langue}.srt"
    chemin.write_text(srt(sortie, origine, total / TAUX), encoding="utf-8")
    print(f"Audio envoyé : {envoyes/TAUX:.2f} s · Durée unique : {total/TAUX:.2f} s")
    print(f"Transcription : {secondes:.2f} s\nSRT : {chemin}")


if __name__ == "__main__":
    main()
