"""Extrait un passage de la piste audio du film en WAV mono à 16 kHz."""
import argparse
import re
import shutil
import subprocess
import wave
from pathlib import Path

# À modifier ici, ou à remplacer avec les options de la ligne de commande.
FILM = Path.home() / "Downloads" / "Los delincuentes - Regarder le film complet ARTE.mp4"
DEBUT = "00:07:40"
DUREE = "00:10:00"
PISTE_AUDIO = 0  # 0 = première piste audio, 1 = deuxième…
TAUX = 16000


def millisecondes(texte):
    """Accepte HH:MM:SS.mmm ou un nombre de secondes."""
    m = re.fullmatch(r"(?:(\d+):([0-5]\d):([0-5]\d)|(\d+))(?:[.,](\d{1,3}))?", texte)
    if m is None:
        raise argparse.ArgumentTypeError("Utilise HH:MM:SS, HH:MM:SS.mmm ou des secondes.")
    h, minutes, s, secondes, fraction = m.groups()
    total = int(secondes) if secondes is not None else int(h) * 3600 + int(minutes) * 60 + int(s)
    return total * 1000 + int((fraction or "").ljust(3, "0"))


def horodatage(ms):
    h, reste = divmod(ms, 3600000)
    minutes, reste = divmod(reste, 60000)
    s, fraction = divmod(reste, 1000)
    return f"{h:02}:{minutes:02}:{s:02}.{fraction:03}"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--film", type=Path, default=FILM)
    p.add_argument("--debut", type=millisecondes, default=DEBUT)
    p.add_argument("--duree", type=millisecondes, default=DUREE)
    p.add_argument("--piste", type=int, default=PISTE_AUDIO)
    args = p.parse_args()
    if not args.film.is_file():
        p.error(f"Film introuvable : {args.film}")
    if args.duree <= 0 or args.piste < 0:
        p.error("La durée doit être positive et l’index de piste doit commencer à 0.")

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        try:
            import imageio_ffmpeg
        except ImportError:
            p.error("Installe imageio-ffmpeg avec uv pip install imageio-ffmpeg.")
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    depart = horodatage(args.debut)
    commande = [ffmpeg, "-nostdin", "-v", "error", "-ss", depart, "-i", str(args.film),
                "-t", horodatage(args.duree), "-map", f"0:a:{args.piste}", "-ac", "1",
                "-ar", str(TAUX), "-c:a", "pcm_s16le", "-f", "s16le", "pipe:1"]
    proc = subprocess.run(commande, capture_output=True)
    if proc.returncode:
        p.exit(1, proc.stderr.decode(errors="replace").strip() + "\n")
    if not proc.stdout:
        p.error("Aucun son extrait. Vérifie le début du passage et la piste audio.")
    duree_ms = round(len(proc.stdout) * 1000 / (2 * TAUX))
    fin = horodatage(args.debut + duree_ms)
    nom = f"{args.film.stem}_{depart}_{fin}_piste{args.piste}.wav".replace(":", "-")
    sortie = Path.cwd() / nom
    try:
        with sortie.open("xb") as fichier, wave.open(fichier, "wb") as wav:
            wav.setparams((1, 2, TAUX, 0, "NONE", ""))
            wav.writeframes(proc.stdout)
    except FileExistsError:
        p.error(f"Cet extrait existe déjà : {sortie}")
    print(f"Extrait : {sortie}\nDébut dans le film : {depart}\nDurée extraite : {horodatage(duree_ms)}")


if __name__ == "__main__":
    main()
