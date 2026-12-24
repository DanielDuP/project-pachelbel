"""The opening 16 violin bars of Pachelbel's Canon in D, parsed from LilyPond notation.

Source: "Canon per 3 Violini e Basso", Johann Pachelbel (1653-1706), LilyPond
typesetting by Michael Fischer v. Mollard for the Mutopia Project
(Mutopia-2015/09/02-2047, CC BY 4.0); music in the public domain.
"""

import re

SCORE_NOTES = ("D3", "E3", "F#3", "G3", "A3", "B3", "C#4", "D4", "E4", "F#4")

VIOLIN = r"""
    fis4 e d cis |
    b a b cis |
    d cis b a |
    g fis g e |
    d8 fis a g fis d  fis e |
    d b d a' g b a g |
    fis d e cis' d fis a a, |
    b g a fis d d' d8. cis16 |
    d cis d d, cis a' e fis d d' cis b cis fis a b |
    g fis e g fis e d cis b a g fis e g fis e |
    d e fis g a e a g fis b a g a g fis e |
    d b b' cis d cis b a g fis e b' a b a g |
    fis8 fis' e4 r8 d fis 4 |
    b a b cis |
    d8 d, cis4 r8 b d4 |
    d4. d8 d g e a |
"""
VIOLIN_START = "c''"
BASS = "d4 a b fis | g d g a |"
BASS_START = "c"
ENTRY_BARS = (2, 4, 6)  # Violin I, II, III enter two bars apart over the ground bass
FINAL_CHORD = ("A3", "D4", "F#3", "D3")  # Violin I, II, III, Bass closing triad

STEPS = "cdefgab"
SEMITONES = (0, 2, 4, 5, 7, 9, 11)
LOW, HIGH = 50, 66  # MIDI D3 and F#4
MIDI_OF = dict(zip((50, 52, 54, 55, 57, 59, 61, 62, 64, 66), SCORE_NOTES))


def parse(text: str, start: str) -> list[tuple[int | None, float]]:
    """Parse LilyPond \\relative notes into [(MIDI pitch or None for rest, quarter-note beats)]."""
    octave = 3 + start.count("'") - start.count(",")
    step = STEPS.index(start[0])
    notes, length = [], 1.0
    for bar in filter(str.strip, text.split("|")):
        bar_notes = []
        tokens = re.findall(r"([a-gr])(is|es)?([',]*)\s*(\d+)?(\.*)", bar)
        for name, accidental, marks, number, dots in tokens:
            if number:
                length = 4.0 / int(number) * (2 - 0.5 ** len(dots))
            if name == "r":
                bar_notes.append((None, length))
                continue
            new = STEPS.index(name)
            octave += -1 if new - step > 3 else (1 if new - step < -3 else 0)
            octave += marks.count("'") - marks.count(",")
            step = new
            midi = 12 * (octave + 1) + SEMITONES[new] + {"is": 1, "es": -1, "": 0}[accidental]
            bar_notes.append((midi, length))
        total = sum(n[1] for n in bar_notes)
        if abs(total - 4.0) > 1e-9:
            raise ValueError(f"bar does not add up to four beats ({total}): {bar.strip()}")
        notes += bar_notes
    return notes


def fold(midi: int, shift: int) -> str:
    """Shift a MIDI note by `shift` semitones, fold into D3..F#4, and return its note name."""
    midi += shift
    while midi > HIGH:
        midi -= 12
    while midi < LOW:
        midi += 12
    return MIDI_OF[midi]


def events() -> list[dict]:
    """Return all 441 score events: voice (0..2 violins, 3 bass), note, written MIDI, beat, beats."""
    violin = parse(VIOLIN, VIOLIN_START)
    bass = parse(BASS, BASS_START)
    last_bar = ENTRY_BARS[0] + len(VIOLIN.strip().splitlines())
    out = []
    for voice, entry in enumerate(ENTRY_BARS):
        beat = entry * 4.0
        for midi, length in violin:
            if beat >= last_bar * 4.0:
                break
            if midi is not None:
                out.append({"voice": voice, "note": fold(midi, -12), "written": midi, "beat": beat, "beats": length})
            beat += length
    for i in range(last_bar * 4):
        midi, length = bass[i % len(bass)]
        out.append({"voice": 3, "note": fold(midi, 12), "written": midi, "beat": float(i), "beats": length})
    for voice, name in enumerate(FINAL_CHORD):
        out.append({"voice": voice, "note": name, "written": None, "beat": last_bar * 4.0, "beats": 4.0, "final": True})
    return sorted(out, key=lambda n: (n["beat"], n["voice"]))
