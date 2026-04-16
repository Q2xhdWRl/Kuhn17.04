"""Field schemas for Zuwendungsbestätigungen — robust against layout variants.

Each field carries:
- anchor_phrases: broad synonym list for fuzzy label matching
- regex_patterns: optional regexes that directly detect a *value* in OCR text
  (e.g. a currency amount, a date). A regex hit → 100 % confidence.
- y_range is intentionally wide (0.0–1.0 for most fields) so the system
  works even when the form layout differs from the official Anhang 37 templates.
  The anchor search already returns the best-scoring match, so a wider window
  just makes it more forgiving.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class FieldDef:
    key: str
    label: str
    mandatory: bool
    anchor_phrases: list[str]
    field_type: str            # "text" | "amount" | "date" | "checkbox" | "textblock"
    regex_patterns: list[str] = field(default_factory=list)   # value regexes
    y_range: tuple[float, float] = (0.0, 1.0)
    search_direction: str = "below"
    search_height: float = 0.05


# ============================================================================
# Common fields — ALL 12 form types
# ============================================================================

def _common_fields() -> list[FieldDef]:
    return [
        # ---- Aussteller ----
        FieldDef(
            key="aussteller",
            label="Aussteller (Name und Anschrift)",
            mandatory=True,
            anchor_phrases=[
                "Aussteller",
                "Aussteller (Name und Anschrift)",
                "Bezeichnung und Anschrift",
                "Name der Einrichtung",
                "Herausgeber",
                "Organisation",
                "Körperschaft",
                "Verein",
                "Zuwendungsempfänger",
                "Empfänger",
                "steuerbegünstigte Einrichtung",
                "steuerbegünstigten Einrichtung",
                "inländische juristische Person",
                "inländischen Stiftung",
            ],
            field_type="text",
            y_range=(0.0, 0.35),
            search_height=0.06,
        ),
        # ---- Zuwendender / Spender ----
        FieldDef(
            key="zuwendender",
            label="Name und Anschrift des Zuwendenden",
            mandatory=True,
            anchor_phrases=[
                "Name und Anschrift des Zuwendenden",
                "Zuwendender",
                "Zuwendungsgeber",
                "Spender",
                "Name des Spenders",
                "Name und Anschrift des Spenders",
                "Zuwendende",
                "Angaben zum Zuwendenden",
            ],
            field_type="text",
            y_range=(0.10, 0.45),
            search_height=0.05,
        ),
        # ---- Betrag in Ziffern ----
        FieldDef(
            key="betrag_ziffern",
            label="Betrag/Wert der Zuwendung (in Ziffern)",
            mandatory=True,
            anchor_phrases=[
                "in Ziffern",
                "Betrag der Zuwendung",
                "Wert der Zuwendung",
                "Spendenbetrag",
                "Betrag",
                "Gesamtbetrag",
                "Zuwendungsbetrag",
                "Höhe der Zuwendung",
                "EUR",
                "Euro",
            ],
            field_type="amount",
            regex_patterns=[
                # 1.234,56 EUR  or  1234,56 €  or  EUR 500,00
                r'\d[\d.]*,\d{2}\s*(?:EUR|€)',
                r'(?:EUR|€)\s*\d[\d.]*,\d{2}',
                # plain  1.234,56  or  1234,56
                r'\b\d{1,3}(?:\.\d{3})*,\d{2}\b',
            ],
            y_range=(0.15, 0.55),
            search_height=0.04,
        ),
        # ---- Betrag in Buchstaben ----
        FieldDef(
            key="betrag_buchstaben",
            label="Betrag/Wert der Zuwendung (in Buchstaben)",
            mandatory=True,
            anchor_phrases=[
                "in Buchstaben",
                "in Worten",
                "Betrag in Worten",
                "Betrag in Buchstaben",
                "Wert in Buchstaben",
            ],
            field_type="text",
            regex_patterns=[
                # German number words
                r'(?i)\b(?:ein|zwei|drei|vier|fünf|sechs|sieben|acht|neun|zehn'
                r'|elf|zwölf|zwanzig|dreißig|vierzig|fünfzig|sechzig|siebzig'
                r'|achtzig|neunzig|hundert|tausend|million)'
                r'(?:und)?(?:ein|zwei|drei|vier|fünf|sechs|sieben|acht|neun|zehn'
                r'|elf|zwölf|zwanzig|dreißig|vierzig|fünfzig|sechzig|siebzig'
                r'|achtzig|neunzig|hundert|tausend|million)*\b',
            ],
            y_range=(0.15, 0.55),
            search_height=0.04,
        ),
        # ---- Tag der Zuwendung ----
        FieldDef(
            key="tag_zuwendung",
            label="Tag der Zuwendung",
            mandatory=True,
            anchor_phrases=[
                "Tag der Zuwendung",
                "Datum",
                "Spendendatum",
                "Zuwendungsdatum",
                "Buchungsdatum",
                "Datum der Zuwendung",
                "Eingangsdatum",
            ],
            field_type="date",
            regex_patterns=[
                # 01.01.2024  or  1. Januar 2024  or  01/01/2024
                r'\b\d{1,2}\.\s*\d{1,2}\.\s*\d{4}\b',
                r'\b\d{1,2}\.\s*(?:Januar|Februar|März|April|Mai|Juni|Juli'
                r'|August|September|Oktober|November|Dezember)\s*\d{4}\b',
                r'\b\d{1,2}/\d{1,2}/\d{4}\b',
            ],
            y_range=(0.15, 0.55),
            search_height=0.04,
        ),
        # ---- Verzicht auf Aufwandserstattung ----
        FieldDef(
            key="verzicht_aufwendungen",
            label="Verzicht auf Erstattung von Aufwendungen (Ja/Nein)",
            mandatory=True,
            anchor_phrases=[
                "Verzicht auf Erstattung",
                "Erstattung von Aufwendungen",
                "Aufwandsverzicht",
                "Aufwandsspende",
                "Verzicht",
                "Aufwandserstattung",
                "Verzichtserklärung",
            ],
            field_type="checkbox",
            y_range=(0.30, 0.65),
            search_height=0.05,
        ),
        # ---- Förderzweck / Verwendungszweck ----
        FieldDef(
            key="foerderzweck",
            label="Förderzweck / begünstigter Zweck",
            mandatory=True,
            anchor_phrases=[
                "nur zur Förderung",
                "begünstigten Zwecks",
                "begünstigter Zwecke",
                "satzungsgemäße Zwecke",
                "satzungsgemäßen Zwecke",
                "Verwendungszweck",
                "Verwendung",
                "Zweck",
                "Förderzweck",
                "Satzungszweck",
                "satzungsgemäß",
            ],
            field_type="textblock",
            y_range=(0.25, 0.70),
            search_direction="within",
            search_height=0.08,
        ),
        # ---- Verwendung der Zuwendung ----
        FieldDef(
            key="verwendung",
            label="Verwendung der Zuwendung",
            mandatory=True,
            anchor_phrases=[
                "Zuwendung wird",
                "unmittelbar",
                "weitergeleitet",
                "unmittelbar für den angegebenen Zweck",
                "Verwendung der Zuwendung",
            ],
            field_type="checkbox",
            y_range=(0.35, 0.80),
            search_height=0.15,
        ),
        # ---- Ort, Datum, Unterschrift ----
        FieldDef(
            key="ort_datum_unterschrift",
            label="Ort, Datum und Unterschrift",
            mandatory=True,
            anchor_phrases=[
                "Ort, Datum und Unterschrift",
                "Ort, Datum, Unterschrift",
                "Ort; Datum und Unterschrift",
                "Unterschrift des Zuwendungsempfängers",
                "Unterschrift(en) und Funktion",
                "Unterschrift",
                "Ort und Datum",
                "Stempel",
                "gezeichnet",
                "gez.",
            ],
            field_type="textblock",
            y_range=(0.50, 0.85),
            search_direction="within",
            search_height=0.06,
        ),
        # ---- Haftungshinweis ----
        FieldDef(
            key="hinweis",
            label="Hinweis (Haftungshinweis)",
            mandatory=True,
            anchor_phrases=[
                "Hinweis:",
                "Hinweis",
                "Wer vorsätzlich oder grob fahrlässig",
                "§ 10b Abs. 4 EStG",
                "§ 10 b Abs. 4",
                "haftet",
                "entgangene Steuer",
                "unrichtige Zuwendungsbestätigung",
            ],
            field_type="textblock",
            y_range=(0.55, 1.0),
            search_height=0.20,
        ),
    ]


# ============================================================================
# Additional: Sachzuwendungen (Anlagen 2, 4, 6, 8, 10, 12)
# ============================================================================

def _sachzuwendung_fields() -> list[FieldDef]:
    return [
        FieldDef(
            key="bezeichnung_sachzuwendung",
            label="Genaue Bezeichnung der Sachzuwendung",
            mandatory=True,
            anchor_phrases=[
                "Genaue Bezeichnung der Sachzuwendung",
                "Bezeichnung der Sachzuwendung",
                "Alter, Zustand, Kaufpreis",
                "Gegenstand der Sachzuwendung",
                "Beschreibung der Sachzuwendung",
            ],
            field_type="textblock",
            y_range=(0.20, 0.55),
            search_direction="below",
            search_height=0.06,
        ),
        FieldDef(
            key="herkunft_sachzuwendung",
            label="Herkunft der Sachzuwendung (Betriebs-/Privatvermögen)",
            mandatory=True,
            anchor_phrases=[
                "Betriebsvermögen",
                "Privatvermögen",
                "Sachzuwendung stammt",
                "Herkunft der Sachzuwendung",
                "Angaben des Zuwendenden",
            ],
            field_type="checkbox",
            y_range=(0.30, 0.65),
            search_height=0.08,
        ),
        FieldDef(
            key="wertermittlung",
            label="Unterlagen zur Wertermittlung",
            mandatory=False,
            anchor_phrases=[
                "Wertermittlung",
                "Rechnung, Gutachten",
                "Geeignete Unterlagen",
                "Wertgutachten",
                "Wertnachweis",
            ],
            field_type="checkbox",
            y_range=(0.35, 0.65),
            search_height=0.04,
        ),
    ]


# ============================================================================
# Additional: Körperschaften (Anlagen 3, 4)
# ============================================================================

def _koerperschaft_fields() -> list[FieldDef]:
    return [
        FieldDef(
            key="freistellungsbescheid",
            label="Freistellungsbescheid / Feststellungsbescheid",
            mandatory=True,
            anchor_phrases=[
                "Freistellungsbescheid",
                "Feststellungsbescheid",
                "§§ 51, 59, 60",
                "§ 60a AO",
                "Freistellung",
                "steuerbefreit",
                "gemeinnützig anerkannt",
                "§ 5 Abs. 1 Nr. 9 KStG",
                "§ 5 Abs. 1 Nr. 9",
                "Gemeinnützigkeit",
                "Körperschaftsteuer befreit",
                "von der Körperschaftsteuer",
            ],
            field_type="checkbox",
            y_range=(0.30, 0.80),
            search_height=0.12,
        ),
        FieldDef(
            key="mitgliedsbeitrag_abzug",
            label="Mitgliedsbeitrag: Abzug nach §10b nicht ausgeschlossen",
            mandatory=False,
            anchor_phrases=[
                "Mitgliedsbeitrag",
                "Abzug nach § 10b",
                "ausgeschlossen",
                "Abzug nach § 10 b",
                "Mitgliedsbeiträge steuerlich",
            ],
            field_type="checkbox",
            y_range=(0.50, 0.85),
            search_height=0.06,
        ),
    ]


# ============================================================================
# Additional: Stiftungen (Anlagen 9–12)
# ============================================================================

def _stiftung_fields() -> list[FieldDef]:
    return [
        FieldDef(
            key="vermoegensstock",
            label="Zuwendung in das zu erhaltende Vermögen (Vermögensstock)",
            mandatory=True,
            anchor_phrases=[
                "Vermögensstock",
                "zu erhaltende Vermögen",
                "verbrauchbare Vermögen",
                "Vermögen der Stiftung",
                "Dotationskapital",
                "Grundstockvermögen",
            ],
            field_type="checkbox",
            y_range=(0.40, 0.80),
            search_height=0.06,
        ),
    ]


# ============================================================================
# Additional: Wählervereinigungen (Anlagen 7, 8)
# ============================================================================

def _waehlervereinigung_fields() -> list[FieldDef]:
    return [
        FieldDef(
            key="vereinsart",
            label="Vereinsart (rechtsfähig/nichtrechtsfähig, ohne Parteicharakter)",
            mandatory=True,
            anchor_phrases=[
                "rechtsfähiger",
                "nichtrechtsfähiger",
                "Parteicharakter",
                "Vereinsart",
                "ohne Parteicharakter",
            ],
            field_type="checkbox",
            y_range=(0.25, 0.55),
            search_height=0.06,
        ),
        FieldDef(
            key="wahlbeteiligung",
            label="Wahlbeteiligung (Bundes-/Landes-/Kommunalebene)",
            mandatory=True,
            anchor_phrases=[
                "Bundesebene",
                "Landesebene",
                "Kommunalebene",
                "Wahlvorschlägen",
                "Wahlbeteiligung",
                "politischen Willensbildung",
            ],
            field_type="checkbox",
            y_range=(0.30, 0.65),
            search_height=0.10,
        ),
        FieldDef(
            key="finanzamt_erfassung",
            label="Finanzamt-Erfassung / steuerlich nicht erfasst",
            mandatory=True,
            anchor_phrases=[
                "Finanzamt",
                "steuerlich nicht erfasst",
                "steuerlich erfasst",
                "StNr",
                "Steuernummer",
            ],
            field_type="checkbox",
            y_range=(0.50, 0.80),
            search_height=0.06,
        ),
    ]


# ============================================================================
# Assemble fields per Anlage type
# ============================================================================

def get_fields_for_anlage(anlage_number: int) -> list[FieldDef]:
    """Return the complete list of field definitions for a given Anlage type."""
    fields = _common_fields()

    if anlage_number in (2, 4, 6, 8, 10, 12):
        fields.extend(_sachzuwendung_fields())

    if anlage_number in (3, 4):
        fields.extend(_koerperschaft_fields())

    if anlage_number in (7, 8):
        fields.extend(_waehlervereinigung_fields())

    if anlage_number in (9, 10, 11, 12):
        fields.extend(_stiftung_fields())

    if anlage_number in (11, 12):
        fields.extend(_koerperschaft_fields()[:1])

    return fields
