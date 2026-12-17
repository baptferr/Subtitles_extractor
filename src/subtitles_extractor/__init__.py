"""Générer les sous-titres d'un film.

Étapes :
  1. Whisper (OpenVINO GPU/CPU ou faster-whisper) : le texte, par blocs de 30 s,
     boucles d'hallucination reprises ;
  2. alignement mot à mot wav2vec2 sur CPU : le calage, guidé par ce que wav2vec2 entend,
     puis contrôle croisé (réplique déplacée ou retirée si wav2vec2 ne l'entend pas) ;
  3. rognage sur la parole détectée par Silero, puis recherche des répliques oubliées par
     Whisper (parole sans sous-titre, retranscrite et confirmée par wav2vec2) ;
  4. mise en forme (deux lignes, durées de lecture), puis SRT.

Sans film en argument, une fenêtre permet de tout régler à la main.
"""
import argparse
from pathlib import Path
import re
import sys

from .reglages import ALIGNEMENTS, LANGUES, MODELES, MOTEURS, Reglages


def secondes(valeur):
    """HH:MM:SS, HH:MM:SS.mmm ou un nombre de secondes."""
    m = re.fullmatch(r"(?:(\d+):([0-5]\d):([0-5]\d)|(\d+))(?:[.,](\d{1,3}))?", valeur.strip())
    if m is None:
        raise argparse.ArgumentTypeError("Utilise HH:MM:SS, HH:MM:SS.mmm ou des secondes.")
    h, minutes, s, brut, fraction = m.groups()
    total = int(brut) if brut is not None else int(h) * 3600 + int(minutes) * 60 + int(s)
    return total + int((fraction or "0").ljust(3, "0")) / 1000


def analyser(argv):
    p = argparse.ArgumentParser(prog="subtitles-extractor", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("film", type=Path, nargs="?", help="Film ou fichier audio ; sans argument, la fenêtre s’ouvre")
    p.add_argument("--debut", type=secondes, default=0, help="Départ dans le fichier (HH:MM:SS)")
    p.add_argument("--duree", type=secondes, help="Durée à traiter, jusqu’à la fin par défaut")
    p.add_argument("--origine-film", type=secondes, default=0,
                   help="Heure du film au début du fichier (pour un extrait WAV)")
    p.add_argument("--piste", type=int, default=0, help="Index de la piste audio, 0 pour la première")
    p.add_argument("--langue", default="es", help=f"Langue du film : {', '.join(LANGUES)}…")
    p.add_argument("--moteur", choices=list(MOTEURS), default="openvino-gpu")
    p.add_argument("--taille", default="large-v3", choices=list(MODELES["openvino"]))
    p.add_argument("--modele", type=Path, help="Dossier d’un modèle Whisper, à la place de --taille")
    p.add_argument("--alignement", choices=[*ALIGNEMENTS, "aucun"], default="grand")
    p.add_argument("--second", choices=list(MODELES["openvino"]),
                   help="Hybride : second modèle Whisper (ex. medium), arbitré par wav2vec2 ; plus long")
    p.add_argument("--sans-reprise", action="store_true", help="Ne pas refaire les blocs qui bouclent")
    p.add_argument("--sans-rognage", action="store_true", help="Ne pas rogner sur la parole Silero")
    p.add_argument("--sans-oublis", action="store_true",
                   help="Ne pas chercher les répliques oubliées par Whisper (parole sans sous-titre)")
    p.add_argument("--brut", action="store_true", help="Sans mise en forme (un sous-titre par segment)")
    p.add_argument("--sortie", type=Path, help="Fichier SRT (nom construit d’après les réglages par défaut)")
    p.add_argument("--ecraser", action="store_true", help="Remplacer le SRT s’il existe")
    args = p.parse_args(argv)
    if args.film is None:
        return None
    if not args.film.is_file():
        p.error(f"Fichier introuvable : {args.film}")
    if not re.fullmatch("[a-z]{2,3}", args.langue):
        p.error("Utilise un code de langue Whisper, par exemple es.")
    if args.piste < 0 or (args.duree is not None and args.duree <= 0):
        p.error("La piste commence à 0 et la durée doit être positive.")
    r = Reglages(film=args.film, debut=args.debut, duree=args.duree, origine=args.origine_film,
                 piste=args.piste, langue=args.langue, moteur=args.moteur, taille=args.taille,
                 reprise_boucles=not args.sans_reprise,
                 alignement=None if args.alignement == "aucun" else args.alignement,
                 rognage=not args.sans_rognage, oublis=not args.sans_oublis, mise_en_forme=not args.brut, sortie=args.sortie,
                 modele_whisper=args.modele, second=args.second)
    if args.second and (not r.alignement or args.second == r.taille):
        p.error("--second demande l'alignement et une taille différente de --taille.")
    if r.hybride() and not r.dossier_whisper(r.second).is_dir():
        p.error(f"Modèle Whisper introuvable : {r.dossier_whisper(r.second)}")
    if not r.dossier_whisper().is_dir():
        p.error(f"Modèle Whisper introuvable : {r.dossier_whisper()}")
    if r.chemin_sortie().exists() and not args.ecraser:
        p.error(f"{r.chemin_sortie()} existe déjà. Ajoute --ecraser ou choisis --sortie.")
    return r


def main(argv=None):
    for flux in (sys.stdout, sys.stderr):  # Console Windows en cp1252 : ne jamais planter sur un caractère.
        flux.reconfigure(errors="replace")
    reglages = analyser(argv)
    if reglages is None:
        from .fenetre import choisir_reglages
        reglages = choisir_reglages()
        if reglages is None:
            print("Annulé.")
            return 0
    from .execution import executer
    try:
        executer(reglages)
    except (ValueError, RuntimeError, OSError) as exc:
        sys.exit(f"Erreur : {exc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
