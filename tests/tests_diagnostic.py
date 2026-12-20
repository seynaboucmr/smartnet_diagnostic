"""Tests automatiques : python -m unittest discover -s tests -v"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from collect import measure_ping, parse_ping_output  # noqa: E402
from diagnostic import diagnose_network  # noqa: E402


class TestClasses(unittest.TestCase):
    """Une situation typique pour chacune des cinq classes."""

    def check(self, expected, **m):
        r = diagnose_network(**m)
        self.assertEqual(r["status"], expected)
        self.assertGreater(r["confidence"], 0.6)

    def test_normal(self):
        self.check("Normal", latency=25, packet_loss=0.3, bandwidth=60, jitter=5, availability=99.5)

    def test_congestion(self):
        self.check("Congestion", latency=150, packet_loss=3, bandwidth=90, jitter=35, availability=95)

    def test_high_latency(self):
        self.check("High_Latency", latency=300, packet_loss=0.5, bandwidth=50, jitter=15, availability=98.5)

    def test_packet_loss(self):
        self.check("Packet_Loss", latency=60, packet_loss=15, bandwidth=45, jitter=30, availability=93)

    def test_connectivity(self):
        self.check("Connectivity_Issue", latency=600, packet_loss=70, bandwidth=1, jitter=100, availability=20)


class TestGardeFous(unittest.TestCase):
    def test_valeur_negative(self):
        r = diagnose_network(-5, 0, 10, 1, 99)
        self.assertEqual(r["status"], "Invalid_Data")

    def test_pourcentage_impossible(self):
        r = diagnose_network(20, 150, 10, 1, 99)
        self.assertEqual(r["status"], "Invalid_Data")

    def test_coupure_totale_par_regle(self):
        r = diagnose_network(0, 0, 0, 0, 0)
        self.assertEqual(r["status"], "Connectivity_Issue")
        self.assertEqual(r["source"], "règle")

    def test_actions_presentes(self):
        r = diagnose_network(60, 15, 45, 30, 93)
        self.assertTrue(len(r["actions"]) >= 1)


class TestCollecte(unittest.TestCase):
    def test_parse_ping_francais(self):
        sortie = "Réponse de 8.8.8.8 : octets=32 temps=20 ms TTL=116\n" * 3 + \
                 "Réponse de 8.8.8.8 : octets=32 temps<1ms TTL=116\n"
        m = parse_ping_output(sortie, sent=5)   # 4 réponses sur 5 envoyées
        self.assertEqual(m["packet_loss"], 20.0)
        self.assertEqual(m["availability"], 100.0)

    def test_aucune_reponse(self):
        m = parse_ping_output("Délai d'attente de la demande dépassé.", sent=4)
        self.assertEqual(m["packet_loss"], 100.0)
        self.assertEqual(m["availability"], 0.0)

    def test_hote_invalide(self):
        with self.assertRaises(ValueError):
            measure_ping("-t 8.8.8.8")


if __name__ == "__main__":
    unittest.main()