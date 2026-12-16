"""Enchaîner les étapes choisies dans les réglages, en chronométrant chacune."""
import json
import os
from pathlib import Path
from time import perf_counter

from .reglages import MOTEURS, cles_etapes, enregistrer_vitesse, estimer


def duree_hms(valeur):
    h, reste = divmod(round(valeur), 3600)
    return f"{h:02}:{reste // 60:02}:{reste % 60:02}"


class Avancement:
    """Une ligne qui se met à jour : pourcentage, temps écoulé et restant estimé."""

    def __init__(self, etape, total):
        self.etape, self.total, self.debut = etape, total, perf_counter()

    def __call__(self, position):
        ecoule = perf_counter() - self.debut
        reste = ecoule * (self.total - position) / position if position else 0
        print(f"\r{self.etape:<22} {position / self.total:6.1%} · écoulé {duree_hms(ecoule)}"
              f" · restant {duree_hms(reste)}", end="", flush=True)

    def fin(self):
        duree = perf_counter() - self.debut
        print(f"\r{self.etape:<22} terminé en {duree_hms(duree)}{' ' * 30}", flush=True)
        return duree


def executer(r):
    """Produire le SRT décrit par les réglages `r`. Renvoie son chemin."""
    if r.moteur.startswith("openvino"):
        import openvino  # noqa: F401
        import openvino_genai  # noqa: F401  Avant toute initialisation du GPU (Intel Arc sous Windows).

    from .alignement import aligner_par_blocs, charger_alignement, retirer_doublons, rogner, zones_parole
    from .audio import TAUX, extraire
    from .sous_titres import mettre_en_forme, srt
    from .transcription import charger_whisper, transcrire

    cles = cles_etapes(r)
    sortie = r.chemin_sortie()
    print(f"{r.film.name} · {MOTEURS[r.moteur]} · {r.taille}{f' + {r.second}' if r.hybride() else ''}"
          f" · langue {r.langue}", flush=True)
    t = perf_counter()
    audio = extraire(r.film, r.debut, r.duree, r.piste)
    duree = len(audio) / TAUX
    print(f"{'Audio':<22} {duree_hms(duree)} extrait en {perf_counter() - t:.1f} s", flush=True)
    estimation = sum(s for _, s, _ in estimer(r, duree))
    print(f"{'Estimation':<22} {duree_hms(estimation)} de calcul au total", flush=True)
    temps = {}

    # 1. Transcription (obligatoire), reprise des boucles comprise si elle est active.
    t = perf_counter()
    decoder = charger_whisper(r.moteur, r.dossier_whisper())
    chargement = perf_counter() - t
    print(f"{'Whisper':<22} chargé en {chargement:.1f} s", flush=True)
    suivi = Avancement("Transcription", duree)
    segments, blocs, avis = transcrire(decoder, audio, r.langue, suivi, reprendre=r.reprise_boucles)
    temps["Transcription"] = chargement + suivi.fin()
    if not (r.reprise_boucles and avis):  # Des blocs refaits fausseraient la vitesse de base.
        enregistrer_vitesse(cles["transcription"], chargement, temps["Transcription"] - chargement, duree)
    del decoder
    sous_titres = [{"start": a, "end": b, "text": texte} for a, b, texte in segments]

    # 1 bis. Hybride : second modèle Whisper, arbitré plus bas par wav2vec2.
    second = None
    if r.hybride():
        t = perf_counter()
        decoder = charger_whisper(r.moteur, r.dossier_whisper(r.second))
        chargement = perf_counter() - t
        print(f"{'Whisper ' + r.second:<22} chargé en {chargement:.1f} s", flush=True)
        suivi = Avancement(f"Transcription {r.second}", duree)
        second = transcrire(decoder, audio, r.langue, suivi, reprendre=r.reprise_boucles)
        temps[f"Transcription {r.second}"] = chargement + suivi.fin()
        if not (r.reprise_boucles and second[2]):
            enregistrer_vitesse(cles["second_modele"], chargement,
                                temps[f"Transcription {r.second}"] - chargement, duree)
        avis += [(heure, f"[{r.second}] {texte}") for heure, texte in second[2]]
        del decoder

    # 2. Alignement mot à mot (optionnel).
    inchanges, retires, decisions = 0, [], []
    if r.alignement:
        t = perf_counter()
        alignement = charger_alignement(r.langue, r.modele_alignement())
        chargement = perf_counter() - t
        print(f"{'Alignement':<22} modèle chargé en {chargement:.1f} s", flush=True)
        suivi = Avancement("Alignement", duree)
        sous_titres, inchanges = aligner_par_blocs(segments, blocs, audio, alignement, progression=suivi)
        sous_titres, retires = retirer_doublons(sous_titres)  # Contrôle croisé Whisper / wav2vec2.
        temps["Alignement"] = chargement + suivi.fin()
        enregistrer_vitesse(cles["alignement"], chargement, temps["Alignement"] - chargement, duree)
        if second:
            from .hybride import fusionner

            suivi = Avancement(f"Alignement {r.second}", duree)
            autres, _ = aligner_par_blocs(second[0], second[1], audio, alignement, progression=suivi)
            autres, _ = retirer_doublons(autres)
            temps[f"Alignement {r.second}"] = suivi.fin()
            if os.environ.get("SOUS_TITRES_INTERMEDIAIRES"):  # Pour régler la fusion sans tout refaire.
                Path(os.environ["SOUS_TITRES_INTERMEDIAIRES"]).write_text(
                    json.dumps({"principal": sous_titres, "second": autres}, ensure_ascii=False, default=float),
                    encoding="utf-8")
            sous_titres, decisions = fusionner(sous_titres, autres)
        del alignement

    # 3. Rognage sur la parole Silero (optionnel).
    if r.rognage:
        t = perf_counter()
        sous_titres, sans_parole = rogner(sous_titres, zones_parole(audio))
        retires += [f"{texte} (aucune parole détectée)" for texte in sans_parole]
        temps["Rognage Silero"] = perf_counter() - t
        enregistrer_vitesse(cles["rognage"], 0, temps["Rognage Silero"], duree)

    # 4. Mise en forme (optionnelle).
    if r.mise_en_forme:
        t = perf_counter()
        sous_titres = mettre_en_forme(sous_titres)
        temps["Mise en forme"] = perf_counter() - t

    sortie.write_text(srt(sous_titres, r.origine + r.debut), encoding="utf-8")
    if r.moteur.startswith("openvino"):
        openvino.shutdown()

    print(f"\n{'Étape':<22} | {'Temps':>8}")
    for etape, secondes in temps.items():
        print(f"{etape:<22} | {duree_hms(secondes):>8}")
    print(f"{'Total':<22} | {duree_hms(sum(temps.values())):>8}")
    print(f"\n{len(sous_titres)} sous-titres · {len(segments)} segments Whisper"
          f"{f' · {inchanges} non recalés' if inchanges else ''}")
    for texte in retires:
        print(f"Retirée (non entendue par wav2vec2) : {texte}")
    for decision, texte, heure in decisions:
        print(f"Hybride, {decision} vers {duree_hms(r.origine + r.debut + heure)} : {texte}")
    for heure, texte in avis:
        print(f"Boucle vers {duree_hms(r.origine + r.debut + heure)} : {texte}")
    print(f"SRT : {sortie}")
    return sortie
