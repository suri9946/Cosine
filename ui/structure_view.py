"""Chemical structure validation and 2D depiction component for COSIN."""

from __future__ import annotations

import base64
import html
import io
import re
from typing import Any

import streamlit as st


def validate_smiles(smiles: str | None) -> tuple[bool, str | None]:
    """Validate SMILES string using RDKit and return (is_valid, canonical_smiles)."""
    if not smiles or not isinstance(smiles, str):
        return False, None
    try:
        from rdkit import Chem
        mol = Chem.MolFromSmiles(smiles.strip())
        if mol is None:
            return False, None
        return True, Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return False, None


def render_rdkit_png_b64(smiles: str | None, size: tuple[int, int] = (300, 300)) -> str | None:
    """Render a 2D molecular depiction PNG (base64) from SMILES via RDKit."""
    valid, canonical = validate_smiles(smiles)
    if not valid or not canonical:
        return None
    try:
        from rdkit import Chem
        from rdkit.Chem import Draw
        mol = Chem.MolFromSmiles(canonical)
        if mol is None:
            return None
        img = Draw.MolToImage(mol, size=size)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return None


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def render_compound_card(run: Any, *, compound_data: dict[str, Any] | None = None) -> None:
    """Render a verified compound structure and plain-text property card."""
    identity = compound_data or {}
    compound_name = _get(run, "compound_name") or identity.get("compound_name") or "Unresolved Compound"
    cid = _get(run, "compound_cid") or identity.get("cid")
    formula = _get(run, "compound_formula") or identity.get("molecular_formula")
    mw = _get(run, "compound_mw")
    if mw is None:
        mw = identity.get("molecular_weight")
    inchikey = _get(run, "compound_inchikey") or identity.get("inchikey")
    smiles = _get(run, "compound_smiles") or identity.get("canonical_smiles")
    png_b64 = _get(run, "structure_png_b64") or identity.get("structure_png_b64")
    router_res = _get(run, "router_result") or {}
    struct_res_status = router_res.get("structure_resolution_status", "resolved") if isinstance(router_res, dict) else "resolved"
    proposed_mod = router_res.get("proposed_modification") if isinstance(router_res, dict) else None
    mod_pos = router_res.get("modification_position") if isinstance(router_res, dict) else None

    def plain(value: Any, unavailable: str = "Unavailable") -> str:
        if value is None or value == "":
            return unavailable
        value_text = html.unescape(str(value))
        value_text = re.sub(
            r"<\s*(?:script|style)\b[^>]*>.*?<\s*/\s*(?:script|style)\s*>",
            " ", value_text, flags=re.IGNORECASE | re.DOTALL,
        )
        value_text = re.sub(r"<[^>]*>", " ", value_text)
        return " ".join(value_text.split()) or unavailable

    mod_status = None
    if struct_res_status == "unresolved_underspecified" and proposed_mod:
        st.warning(
            "Modification Status ? Unresolved Derivative Structure: "
            f"the proposed {plain(proposed_mod)} modification on {plain(compound_name)} "
            f"(substitution position: {plain(mod_pos or 'unspecified')}) does not identify one unique molecular structure. "
            "The parent compound structure is shown; no derivative structure has been fabricated."
        )
        card_heading = f"Parent Compound Only: {plain(compound_name)}"
        mod_status = f"Unresolved ({plain(proposed_mod)}, position: {plain(mod_pos or 'unspecified')})"
    else:
        card_heading = plain(compound_name)

    is_valid_smiles, canonical_smiles = validate_smiles(smiles)
    display_smiles = canonical_smiles or plain(smiles)

    source_label = f"Source: PubChem CID {plain(cid)}" if cid else "Source: Unavailable"
    if not png_b64 and is_valid_smiles:
        png_b64 = render_rdkit_png_b64(display_smiles)
        if png_b64:
            source_label = f"Source: RDKit 2D depiction from SMILES ({'PubChem CID ' + str(cid) if cid else 'verified SMILES'})"

    col_img, col_meta = st.columns([1, 2])
    with col_img:
        if png_b64:
            try:
                img_bytes = base64.b64decode(png_b64)
                st.image(img_bytes, width=280)
                st.caption(source_label)
            except Exception:
                st.info("Structure image unavailable.")
        else:
            st.info("Structure unavailable.")
            if smiles:
                st.code(display_smiles, language=None)

    mw_text = f"{mw:.2f} g/mol" if isinstance(mw, (int, float)) else plain(mw)
    with col_meta:
        # Native Streamlit text elements keep untrusted provider metadata out of
        # raw HTML and prevent markup from appearing as a code-like fragment.
        with st.container(border=True):
            st.text(card_heading)
            if mod_status:
                st.text(f"Modification Status: {mod_status}")
            st.text(f"PubChem CID: {plain(cid)}")
            st.text(f"Molecular Formula: {plain(formula)}")
            st.text(f"Molecular Weight: {mw_text}")
            st.text(f"InChIKey: {plain(inchikey)}")
            st.text(f"SMILES: {display_smiles}")
