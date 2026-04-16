"""Validate completeness of extracted fields and generate warnings.

Checks mandatory fields, applies cross-field validation rules, and
assigns an overall traffic-light status (green/yellow/red).
"""

from __future__ import annotations

from backend.field_definitions import get_fields_for_anlage
from backend.models import ExtractedField, FormClassification, ValidationResult


def validate_completeness(
    fields: list[ExtractedField],
    classification: FormClassification,
) -> ValidationResult:
    """Check extracted fields against the mandatory field schema.

    Parameters
    ----------
    fields : list[ExtractedField]
        Fields as returned by ``field_extractor.extract_fields``.
    classification : FormClassification
        The classified form type.

    Returns
    -------
    ValidationResult
        Complete validation result with score, status, and warnings.
    """
    field_defs = get_fields_for_anlage(classification.anlage_number)
    mandatory_keys = {fd.key for fd in field_defs if fd.mandatory}
    field_map = {f.field_key: f for f in fields}

    warnings: list[str] = []
    mandatory_found = 0
    mandatory_total = len(mandatory_keys)

    for key in mandatory_keys:
        f = field_map.get(key)
        if f is None or f.status == "missing":
            label = f.label if f else key
            warnings.append(f"Pflichtfeld fehlt: {label}")
        elif f.status == "uncertain":
            mandatory_found += 1  # count as found but warn
            if f.value == "(Feld leer)":
                warnings.append(f"Feld leer (nicht ausgefüllt): {f.label}")
            else:
                warnings.append(f"Pflichtfeld unsicher: {f.label} (Konfidenz: {f.confidence:.0%})")
        else:
            mandatory_found += 1

    # --- Cross-field validation rules ---

    betrag_z = field_map.get("betrag_ziffern")
    betrag_b = field_map.get("betrag_buchstaben")

    if betrag_z and betrag_z.status == "found" and (not betrag_b or betrag_b.status == "missing"):
        warnings.append("Betrag in Ziffern vorhanden, aber Betrag in Buchstaben fehlt")
    if betrag_b and betrag_b.status == "found" and (not betrag_z or betrag_z.status == "missing"):
        warnings.append("Betrag in Buchstaben vorhanden, aber Betrag in Ziffern fehlt")

    # Sachzuwendungen: if Betriebsvermögen, check for proper valuation
    if classification.anlage_number in (2, 4, 6, 8, 10, 12):
        bezeichnung = field_map.get("bezeichnung_sachzuwendung")
        if not bezeichnung or bezeichnung.status == "missing":
            warnings.append("Sachzuwendung: Genaue Bezeichnung fehlt (Alter, Zustand, Kaufpreis)")

    # Körperschaften/Stiftungen: check for Freistellungs-/Feststellungsbescheid
    if classification.anlage_number in (3, 4, 11, 12):
        frei = field_map.get("freistellungsbescheid")
        if not frei or frei.status == "missing":
            warnings.append("Freistellungs-/Feststellungsbescheid fehlt oder nicht erkennbar")

    # Stiftungen: Vermögensstock
    if classification.anlage_number in (9, 10, 11, 12):
        vs = field_map.get("vermoegensstock")
        if not vs or vs.status == "missing":
            warnings.append("Angabe zum Vermögensstock fehlt")

    # Unterschrift check
    unterschrift = field_map.get("ort_datum_unterschrift")
    if unterschrift and unterschrift.status == "missing":
        warnings.append("Ort, Datum und Unterschrift nicht erkennbar")

    # Hinweis block
    hinweis = field_map.get("hinweis")
    if not hinweis or hinweis.status == "missing":
        warnings.append("Haftungshinweis-Textblock fehlt oder nicht erkennbar")

    # --- Compute score and traffic light ---
    completeness = mandatory_found / mandatory_total if mandatory_total > 0 else 0.0

    if completeness >= 0.9:
        status = "green"
    elif completeness >= 0.7:
        status = "yellow"
    else:
        status = "red"

    return ValidationResult(
        classification=classification,
        fields=fields,
        completeness_score=round(completeness, 2),
        mandatory_found=mandatory_found,
        mandatory_total=mandatory_total,
        status=status,
        warnings=warnings,
    )
