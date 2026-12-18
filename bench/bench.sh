#!/bin/bash
# Usage: bench.sh  - short code, German text, long English story; prints tok/s.
cd "$(dirname "$0")"
mkdir -p logs
python3 ask.py "Schreibe eine Python-Funktion, die prüft, ob eine Zahl eine Primzahl ist." 400 | tail -1 | grep -o "tok/s.*"
python3 ask.py "Erkläre in drei Absätzen, wie ein Wärmepumpen-Heizkreis funktioniert." 900 > logs/de.log; tail -1 logs/de.log | grep -o "tok/s.*"
python3 ask.py "Write a detailed story about a lighthouse keeper, at least 1500 words." 1500 | tail -1 | grep -o "tok/s.*"
