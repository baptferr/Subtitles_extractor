"""Étape 2 du test hybride : aligner mot à mot les segments OpenVINO avec wav2vec2 (WhisperX, CPU)."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from outils_whisperx import aligner, ecrire, lire_wav


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dossier", type=Path, help="Dossier hybride_* créé par tester_hybride_openvino.py")
    p.add_argument("--modele-alignement", help="Nom Hugging Face ou dossier local du modèle wav2vec2")
    args = p.parse_args()
    donnees = json.loads((args.dossier / "segments_openvino.json").read_text(encoding="utf-8"))
    if donnees["debut"]:
        p.error("Ce test suppose un WAV lu depuis son début (--debut 00:00:00).")
    audio = lire_wav(donnees["media"])

    t = perf_counter()
    alignes = aligner(donnees["segments"], audio, donnees["langue"],
                      modele_alignement=args.modele_alignement)
    secondes = perf_counter() - t
    chemin = ecrire(args.dossier, "hybride_aligne", alignes, donnees["origine"], donnees["duree"])
    print(f"Alignement (chargement compris) : {secondes:.2f} s · {len(alignes)} segments")
    print(f"Total hybride : {donnees['chargement_s'] + donnees['transcription_s'] + secondes:.2f} s")
    print(f"SRT : {chemin}")


if __name__ == "__main__":
    main()
