from agents.retrieval import fda_inactive_ingredients as fda_iid


def test_normalize_reads_current_fda_download_column_names():
    row = {
        "Inactive Ingredient": "Example Excipient",
        "Route": "ORAL",
        "Dosage Form": "TABLET",
        "CAS Number": "0-00-0",
        "UNII": "EXAMPLE",
        "Potency Amount": "12.5",
        "Potency Unit": "mg",
    }

    assert fda_iid._normalize_iid_row(row) == {
        "ingredient": "Example Excipient",
        "route": "ORAL",
        "dosage_form": "TABLET",
        "max_potency": "12.5 mg",
    }


def test_normalize_keeps_legacy_cached_csv_column_names():
    row = {
        "INGREDIENT_NAME": "Example Excipient",
        "ROUTE": "ORAL",
        "DOSAGE_FORM": "TABLET",
        "POTENCY_AMOUNT": "12.5",
        "POTENCY_UNIT": "mg",
    }

    assert fda_iid._normalize_iid_row(row)["max_potency"] == "12.5 mg"


def test_fda_iid_url_uses_current_official_download_link():
    assert fda_iid.FDA_IID_URL == "https://www.fda.gov/media/195788/download?attachment="
