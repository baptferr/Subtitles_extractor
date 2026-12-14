"""Comparer le calage de plusieurs SRT sans référence, avec un VAD Silero serré comme repère.

Mesures (temps du film) :
- avance : écart entre le début du sous-titre et la première parole qu’il couvre
  (0 si le sous-titre commence pendant la parole) ;
- silence affiché : temps d’affichage pendant lequel le VAD n’entend personne ;
- parole non couverte : parole détectée sans aucun sous-titre affiché.
Le VAD se trompe aussi (musique, bruits) : ces chiffres servent à comparer des SRT entre eux.
"""
import argparse
from pathlib import Path
import re
import statistics
import wave

import numpy as np

from compare_3_modes import TAUX, heure

HORO = r"(\d+):(\d\d):(\d\d)[,.](\d{3})"


def lire_srt(chemin):
    blocs = []
    for m in re.finditer(HORO + r"\s*-->\s*" + HORO + r"[^\n]*\n(.*?)(?:\n\s*\n|\Z)",
                         Path(chemin).read_text(encoding="utf-8-sig"), re.S):
        g = list(map(int, m.groups()[:8]))
        a = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000
        b = g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000
        blocs.append((a, b, " ".join(m.group(9).split())))
    return blocs


def parole(chemin_wav, origine):
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    with wave.open(str(chemin_wav), "rb") as wav:
        audio = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float32) / 32768
    options = VadOptions(threshold=0.5, min_silence_duration_ms=250, min_speech_duration_ms=100,
                         speech_pad_ms=30)
    zones = [(origine + z["start"] / TAUX, origine + z["end"] / TAUX)
             for z in get_speech_timestamps(audio, vad_options=options)]
    return zones, origine + len(audio) / TAUX


def recouvrement(intervalles_a, intervalles_b):
    total = 0.0
    for a, b in intervalles_a:
        for c, d in intervalles_b:
            if d <= a:
                continue
            if c >= b:
                break
            total += min(b, d) - max(a, c)
    return total


def fusion(intervalles):
    sortie = []
    for a, b in sorted(intervalles):
        if sortie and a <= sortie[-1][1]:
            sortie[-1] = (sortie[-1][0], max(sortie[-1][1], b))
        else:
            sortie.append((a, b))
    return sortie


def mesurer(blocs, zones):
    avances = []
    for a, b, _ in blocs:
        suivantes = [max(a, c) for c, d in zones if d > a and c < b]
        if suivantes:
            avances.append(min(suivantes) - a)
    affichage = fusion([(a, b) for a, b, _ in blocs])
    duree_affichee = sum(b - a for a, b in affichage)
    duree_parole = sum(b - a for a, b in zones)
    commun = recouvrement(affichage, zones)
    tri = sorted(avances)
    return {
        "n": len(blocs),
        "sans_parole": len(blocs) - len(avances),
        "avance_med": statistics.median(tri) if tri else float("nan"),
        "avance_p90": tri[int(0.9 * (len(tri) - 1))] if tri else float("nan"),
        "avance_03": sum(x > 0.3 for x in tri) / len(tri) if tri else float("nan"),
        "avance_1": sum(x > 1 for x in tri) / len(tri) if tri else float("nan"),
        "duree_max": max((b - a for a, b, _ in blocs), default=0),
        "silence_affiche": duree_affichee - commun,
        "parole_non_couverte": duree_parole - commun,
        "parole": duree_parole,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("wav", type=Path)
    p.add_argument("srt", type=Path, nargs="+")
    p.add_argument("--origine-film", type=heure, default=0, help="Heure du film au début du WAV")
    args = p.parse_args()
    zones, fin = parole(args.wav, args.origine_film)
    print(f"Parole détectée (VAD serré) : {sum(b - a for a, b in zones):.1f} s en {len(zones)} zones\n")
    print(f"{'SRT':<34} | {'Nb':>4} | {'Sans parole':>11} | {'Avance méd.':>11} | {'Avance p90':>10} | "
          f"{'> 0,3 s':>7} | {'> 1 s':>6} | {'Durée max':>9} | {'Silence affiché':>15} | {'Parole non couverte':>19}")
    for chemin in args.srt:
        m = mesurer(lire_srt(chemin), zones)
        nom = f"{chemin.parent.name}/{chemin.name}"[-34:]
        print(f"{nom:<34} | {m['n']:>4} | {m['sans_parole']:>11} | {m['avance_med']:>9.2f} s | "
              f"{m['avance_p90']:>8.2f} s | {m['avance_03']:>7.0%} | {m['avance_1']:>6.0%} | "
              f"{m['duree_max']:>7.1f} s | {m['silence_affiche']:>13.1f} s | "
              f"{m['parole_non_couverte']:>9.1f} s ({m['parole_non_couverte'] / m['parole']:.0%})")


if __name__ == "__main__":
    main()
