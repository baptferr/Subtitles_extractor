"""Confronter un SRT aux retours notés en regardant le film (references/*_retours.csv).

Pour chaque retour, la réplique est cherchée dans le SRT près de son ancienne position, puis :
- avance / retard : son début est comparé à l'heure entendue (précision : la seconde,
  donc une heure entendue H veut dire un début réel entre H et H + 1 s) ;
- hallucination : elle ne doit plus apparaître ;
- arrière-plan : on indique seulement si elle est encore là.
"""
import argparse
import csv
from difflib import SequenceMatcher
from pathlib import Path
import re
import unicodedata

HORO = r"(\d+):(\d\d):(\d\d)[,.](\d{3})"
TOLERANCE = 0.5  # s autour de l'intervalle [H, H + 1] encore jugé « à l'heure »
# Écart toléré pour une réplique jugée bien calée : les décalages de 0,6–0,7 s ont été jugés
# « bien placés » au visionnage.
TOLERANCE_REGRESSION = 0.8


def secondes(texte):
    """HH:MM:SS ou HH:MM:SS,mmm."""
    h, m, s, ms = re.fullmatch(r"(\d+):(\d\d):(\d\d)(?:[,.](\d{3}))?", texte.strip()).groups()
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms or 0) / 1000


def lettres(texte):
    sans_accents = unicodedata.normalize("NFD", texte.casefold())
    return re.sub(r"[^a-zñ0-9]", "", "".join(c for c in sans_accents if not unicodedata.combining(c)))


def lire_srt(chemin):
    blocs = []
    for m in re.finditer(HORO + r"\s*-->\s*" + HORO + r"[^\n]*\n(.*?)(?:\n\s*\n|\Z)",
                         Path(chemin).read_text(encoding="utf-8-sig"), re.S):
        g = list(map(int, m.groups()[:8]))
        blocs.append((g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000,
                      g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000, " ".join(m.group(9).split()),
                      [l.strip() for l in m.group(9).splitlines() if l.strip()]))
    return blocs


def presence(cherche, texte):
    """Part (0 à 1) des lettres de `cherche` retrouvées dans `texte`, dans l'ordre."""
    a, b = lettres(cherche), lettres(texte)
    if not a:
        return 0.0
    blocs = SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks()
    return sum(bloc.size for bloc in blocs) / len(a)


def trouver(srt, texte, vers, rayon=20):
    """Sous-titre le plus ressemblant à `texte` à ± `rayon` s de `vers` : (bloc, présence)."""
    # À présence égale, préférer le sous-titre qui ressemble aussi à `texte` dans l'autre sens :
    # une longue réplique contient en désordre les lettres d'une courte (« ¿Comiendo uno? »).
    candidats = [(presence(texte, t), presence(t, texte), bloc) for bloc in srt for a, b, t, _ in [bloc]
                 if abs(a - vers) <= rayon]
    if not candidats:
        return None, 0.0
    score, _, bloc = max(candidats, key=lambda c: c[0] + 0.5 * c[1])
    return bloc, score


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("srt", type=Path, nargs="+")
    p.add_argument("--retours", type=Path, default=Path("references/los-delincuentes_retours.csv"))
    args = p.parse_args()
    with args.retours.open(encoding="utf-8-sig", newline="") as fichier:
        retours = list(csv.DictReader(fichier, delimiter=";"))

    for chemin in args.srt:
        srt = lire_srt(chemin)
        print(f"\n== {chemin}")
        bons = total = 0
        for r in retours:
            ancien, texte, probleme = secondes(r["Début SRT"]), r["Texte du SRT"], r["Problème"]
            if "bien calé" in probleme:
                continue  # Traité à part : régressions, plus bas.
            if srt and "sans dialogue" not in probleme and not srt[0][0] - 30 <= ancien <= srt[-1][1] + 30:
                continue  # Retour sur une partie du film que ce SRT ne couvre pas.
            if "sans dialogue" in probleme:  # Plage sans parole : tout sous-titre y est halluciné.
                fin = secondes(r["Fin SRT"])
                if not srt or srt[0][0] > fin + 60 or srt[-1][1] < ancien:
                    continue  # Le SRT ne couvre pas cette plage.
                dedans = [t for a, b, t, _ in srt if a < fin and b > ancien]
                total += 1
                bons += not dedans
                verdict = "OK, aucun" if not dedans else f"{len(dedans)} hallucination(s)"
                print(f"  {r['Début SRT'][:8]}  {probleme[:24]:<24} → {'—':<12} {verdict:<16} {' / '.join(dedans)[:60]}")
                continue
            # Une hallucination courte (« Gracias. ») se cherche tout près, pour ne pas en trouver une autre.
            court = len(lettres(texte)) < 12  # « Gracias. » revient souvent : chercher tout près.
            bloc, score = trouver(srt, texte, ancien, rayon=3 if court and ("hallucination" in probleme or probleme == "réelle") else 20)
            trouve = bloc is not None and score >= 0.7
            if "manquant" in probleme:  # Fenêtre [Début SRT, Fin SRT] qui devrait contenir des répliques.
                total += 1
                fin = secondes(r["Fin SRT"])
                dedans = [t for a, b, t, _ in srt if a < fin and b > ancien]
                bons += bool(dedans)
                verdict = f"{len(dedans)} sous-titre(s)" if dedans else "toujours absent"
                bloc, trouve, texte = (None, False, " / ".join(dedans) or texte)
            elif probleme == "regroupée à tort":  # Doit ouvrir son propre sous-titre.
                total += 1
                seule = trouve and presence(texte, bloc[3][0]) >= 0.7
                bons += seule
                verdict = "OK, séparée" if seule else ("toujours regroupée" if trouve else "introuvable")
            elif probleme == "doublon":  # Une seule occurrence attendue, à l'heure entendue.
                total += 1
                vues = [b for b in srt if abs(b[0] - ancien) <= 15 and presence(texte, b[2]) >= 0.7]
                entendu = secondes(r["Heure entendue (film, à la seconde)"])
                bonne = len(vues) == 1 and entendu - TOLERANCE <= vues[0][0] <= entendu + 1 + TOLERANCE
                bons += bonne
                bloc, trouve = (vues[0], True) if vues else (None, False)
                verdict = "OK, une fois" if bonne else f"{len(vues)} fois"
            elif probleme == "réelle":  # Réplique réelle qu'un filtre ne doit pas retirer.
                total += 1
                bons += trouve
                verdict = "OK, présente" if trouve else "retirée à tort"
            elif "hallucination" in probleme:
                # Chercher une ligne qui soit cette réplique, pas une ligne qui la contienne :
                # « 324.900. » halluciné est contenu dans « 324.900 dólares. », réel.
                lignes = [(bloc, l) for bloc in srt if abs(bloc[0] - ancien) <= (3 if court else 20)
                          for l in bloc[3] if presence(texte, l) >= 0.7 and presence(l, texte) >= 0.7]
                trouve = bool(lignes)
                bloc = lignes[0][0] if lignes else None
                total += 1
                bons += not trouve
                verdict = "OK, retirée" if not trouve else "toujours là"
            elif r["Heure entendue (film, à la seconde)"] and "arrière-plan" not in probleme:
                total += 1
                entendu = secondes(r["Heure entendue (film, à la seconde)"])
                if not trouve:
                    verdict = "introuvable"
                else:
                    ecart = 0.0 if entendu <= bloc[0] <= entendu + 1 else \
                        (bloc[0] - entendu if bloc[0] < entendu else bloc[0] - entendu - 1)
                    ok = abs(ecart) <= TOLERANCE
                    bons += ok
                    verdict = "OK" if ok else (f"avance {-ecart:.1f} s" if ecart < 0 else f"retard {ecart:.1f} s")
            else:
                verdict = "présente" if trouve else "absente"
            debut = f"{int(bloc[0] // 3600):02}:{int(bloc[0] % 3600 // 60):02}:{bloc[0] % 60:06.3f}" if trouve else "—"
            print(f"  {r['Début SRT'][:8]}  {probleme[:24]:<24} → {debut:<12} {verdict:<16} {texte[:45]}")
        print(f"  Résultat : {bons}/{total} retours corrigés")
        for r in retours:
            if "bien calé" in r["Problème"] and srt and secondes(r["Début SRT"]) < srt[-1][1] \
                    and secondes(r["Fin SRT"]) > srt[0][0]:  # Plage couverte par ce SRT.
                regressions(r, retours, srt, args.retours.parent)


def regressions(plage, retours, srt, dossier):
    """Les sous-titres jugés bien calés dans le SRT examiné doivent le rester (± TOLERANCE)."""
    debut, fin = secondes(plage["Début SRT"]), secondes(plage["Fin SRT"])
    signales = [lettres(r["Texte du SRT"]) for r in retours if r["Texte du SRT"]]
    reference = [b for b in lire_srt(dossier / plage["SRT examiné"]) if debut <= b[0] <= fin
                 and not any(s and s in lettres(b[2]) for s in signales)]
    deplaces = []
    for a, _, texte, lignes in reference:
        # Chercher la première ligne : la réplique a pu être regroupée ou séparée autrement.
        tete = lignes[0]
        candidats = [(presence(tete, l), bloc, k) for bloc in srt if abs(bloc[0] - a) <= 5
                     for k, l in enumerate(bloc[3])]
        score, bloc, k = max(candidats, key=lambda c: (round(c[0], 2), -abs(c[1][0] - a)), default=(0, None, 0))
        if bloc is None or score < 0.8:
            deplaces.append(f"disparu      {texte[:50]}")
        elif k > 0:
            pass  # Regroupée sous la réplique précédente : jugé sans gêne au visionnage.
        elif abs(bloc[0] - a) > TOLERANCE_REGRESSION:
            deplaces.append(f"{bloc[0] - a:+5.1f} s      {texte[:50]}")
    print(f"  Plage bien calée {plage['Début SRT'][:8]}–{plage['Fin SRT'][:8]} : "
          f"{len(reference) - len(deplaces)}/{len(reference)} sous-titres conservés")
    for ligne in deplaces:
        print(f"    régression : {ligne}")


if __name__ == "__main__":
    main()
