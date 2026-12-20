"""Collecte de mesures réelles avec la commande ping (Windows, Linux, macOS)."""
import platform
import re
import statistics
import subprocess

# Fonctionne avec ping en français ("temps=25 ms", "temps<1ms") ou en anglais ("time=25ms")
PATTERN = re.compile(r"(?:temps|time)\s*[=<]\s*(\d+(?:[.,]\d+)?)\s*ms", re.IGNORECASE)
HOST_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.\-:]*$")


def parse_ping_output(output, sent):
    """Transforme la sortie texte de ping en mesures exploitables par le modèle."""
    times = [float(t.replace(",", ".")) for t in PATTERN.findall(output)]
    received = len(times)
    loss = 100 * (sent - received) / sent
    latency = statistics.mean(times) if times else 0.0
    jitter = (statistics.mean(abs(a - b) for a, b in zip(times, times[1:]))
              if len(times) > 1 else 0.0)
    return {
        "latency": round(latency, 2),
        "packet_loss": round(loss, 2),
        "jitter": round(jitter, 2),
        # Approximation : la cible est considérée disponible si elle répond au moins une fois
        "availability": 100.0 if received > 0 else 0.0,
    }


def measure_ping(host="8.8.8.8", count=10):
    """Lance ping vers `host` et renvoie latence, perte, gigue et disponibilité."""
    # Sécurité : empêche qu'un texte saisi soit interprété comme une option de la commande
    if not HOST_PATTERN.match(host):
        raise ValueError("Adresse ou nom d'hôte invalide.")
    flag = "-n" if platform.system() == "Windows" else "-c"
    result = subprocess.run(["ping", flag, str(count), host],
                            capture_output=True, text=True, errors="replace",
                            timeout=10 + 2 * count)
    return parse_ping_output(result.stdout, count)


if __name__ == "__main__":
    print(measure_ping("8.8.8.8", 4))