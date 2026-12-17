"""Enchaîner les étapes choisies dans les réglages, en chronométrant chacune."""
import json
import os
import threading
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

    from .alignement import Ecoute, aligner_et_nettoyer, charger_alignement, rogner, zones_parole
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
    debut_calcul = perf_counter()

    # 1. Transcription (obligatoire), reprise des boucles et des formules si elle est active.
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

    # 1 bis. Hybride : second modèle Whisper, arbitré plus bas par wav2vec2. Il tourne sur le
    # GPU pendant que le CPU aligne la première transcription : les deux avancent ensemble.
    hybride = {}

    def transcrire_second():
        try:
            t = perf_counter()
            decodeur = charger_whisper(r.moteur, r.dossier_whisper(r.second))
            hybride["chargement"] = perf_counter() - t
            hybride["resultat"] = transcrire(decodeur, audio, r.langue, None, reprendre=r.reprise_boucles)
            hybride["duree"] = perf_counter() - t
        except BaseException as exc:  # Relancée dans le fil principal.
            hybride["erreur"] = exc

    fil = None
    if r.hybride():
        if r.alignement:
            print(f"{'Whisper ' + r.second:<22} lancé en parallèle de l'alignement", flush=True)
        fil = threading.Thread(target=transcrire_second, daemon=True)
        fil.start()

    def attendre_second():
        if fil.is_alive():
            print(f"{'Whisper ' + r.second:<22} en cours, attente…", flush=True)
        fil.join()
        if "erreur" in hybride:
            raise hybride["erreur"]
        temps[f"Transcription {r.second} (en parallèle)"] = hybride["duree"]
        second = hybride["resultat"]
        if not (r.reprise_boucles and second[2]):
            enregistrer_vitesse(cles["second_modele"], hybride["chargement"],
                                hybride["duree"] - hybride["chargement"], duree)
        avis.extend((heure, f"[{r.second}] {texte}") for heure, texte in second[2])
        return second

    # 2. Alignement mot à mot (optionnel).
    inchanges, retires, decisions = 0, [], []
    if r.alignement:
        t = perf_counter()
        alignement = charger_alignement(r.langue, r.modele_alignement())
        chargement = perf_counter() - t
        print(f"{'Alignement':<22} modèle chargé en {chargement:.1f} s", flush=True)
        # Ce que wav2vec2 entend, calculé une fois pour tous les alignements qui suivent.
        suivi = Avancement("Écoute wav2vec2", duree)
        ecoute = Ecoute(alignement, audio, blocs, progression=suivi)
        temps["Écoute wav2vec2"] = chargement + suivi.fin()
        suivi = Avancement("Alignement", duree)
        # Contrôle croisé Whisper / wav2vec2 compris : répétitions hallucinées retirées, blocs réalignés.
        sous_titres, inchanges, retires = aligner_et_nettoyer(segments, blocs, audio, alignement, progression=suivi,
                                                              ecoute=ecoute)
        temps["Alignement"] = suivi.fin()
        enregistrer_vitesse(cles["alignement"], chargement,
                            temps["Écoute wav2vec2"] + temps["Alignement"] - chargement, duree)
        if fil:
            from .hybride import fusionner

            second = attendre_second()
            suivi = Avancement(f"Alignement {r.second}", duree)
            # Blocs du second modèle pris dans l'écoute commune (bornes différentes) : le second
            # avis n'a pas besoin d'un calage exact, et wav2vec2 n'est pas relancé.
            autres, _, retires_second = aligner_et_nettoyer(second[0], second[1], audio, alignement, progression=suivi,
                                                            ecoute=ecoute, approche=True)
            retires += [f"{texte} [{r.second}]" for texte in retires_second]
            temps[f"Alignement {r.second}"] = suivi.fin()
            if os.environ.get("SOUS_TITRES_INTERMEDIAIRES"):  # Pour régler la fusion sans tout refaire.
                Path(os.environ["SOUS_TITRES_INTERMEDIAIRES"]).write_text(
                    json.dumps({"principal": sous_titres, "second": autres}, ensure_ascii=False, default=float),
                    encoding="utf-8")
            sous_titres, decisions = fusionner(sous_titres, autres)
        del ecoute
    elif fil:
        attendre_second()  # Sans alignement, pas d'arbitre : le second modèle n'est pas utilisé.

    # 3. Rognage sur la parole Silero (optionnel).
    if r.rognage:
        t = perf_counter()
        zones = zones_parole(audio)
        sous_titres, sans_parole = rogner(sous_titres, zones)
        retires += [f"{texte} (aucune parole détectée)" for texte in sans_parole]
        temps["Rognage Silero"] = perf_counter() - t
        enregistrer_vitesse(cles["rognage"], 0, temps["Rognage Silero"], duree)

    # 3 bis. Répliques oubliées par Whisper : parole Silero sans sous-titre, retranscrite avec du
    # contexte, gardée si wav2vec2 l'entend (optionnel ; alignement et rognage requis).
    retrouvees = []
    if r.oublis_actifs():
        from .oublis import retrouver

        t = perf_counter()
        decoder = charger_whisper(r.moteur, r.dossier_whisper())
        chargement = perf_counter() - t
        suivi = Avancement("Répliques oubliées", duree)
        retrouvees, examinees = retrouver(sous_titres, zones, audio, decoder, alignement, r.langue, progression=suivi)
        temps["Répliques oubliées"] = chargement + suivi.fin()
        enregistrer_vitesse(cles["oublis"], chargement, temps["Répliques oubliées"] - chargement, duree)
        del decoder
        sous_titres = sorted(sous_titres + retrouvees, key=lambda s: s["start"])
    if r.alignement:
        del alignement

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
    print(f"{'Total (temps réel)':<22} | {duree_hms(perf_counter() - debut_calcul):>8}")
    print(f"\n{len(sous_titres)} sous-titres · {len(segments)} segments Whisper"
          f"{f' · {inchanges} non recalés' if inchanges else ''}")
    for texte in retires:
        print(f"Retirée (non entendue par wav2vec2) : {texte}")
    for decision, texte, heure in decisions:
        print(f"Hybride, {decision} vers {duree_hms(r.origine + r.debut + heure)} : {texte}")
    for s in retrouvees:
        print(f"Retrouvée vers {duree_hms(r.origine + r.debut + s['start'])} : {s['text']}")
    for heure, texte in avis:
        print(f"Reprise vers {duree_hms(r.origine + r.debut + heure)} : {texte}")
    print(f"SRT : {sortie}")
    return sortie
