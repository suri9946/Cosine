"""Chemical structure validation and 2D depiction component for COSIN."""

from __future__ import annotations

import base64
import io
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


def render_compound_card(run: Any) -> None:
    """Render a compound identity card with validated 2D structure and source citation."""
    compound_name = _get(run, "compound_name") or "Unresolved Compound"
    cid = _get(run, "compound_cid")
    formula = _get(run, "compound_formula") or "N/A"
    mw = _get(run, "compound_mw")
    smiles = _get(run, "compound_smiles")
    png_b64 = _get(run, "structure_png_b64")

    is_valid_smiles, canonical_smiles = validate_smiles(smiles)
    display_smiles = canonical_smiles or smiles or "Unavailable"

    source_label = f"Source: PubChem CID {cid}" if cid else "Source: Unavailable"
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
            st.info("Structure unavailable — compound not found in PubChem.")
            if smiles:
                st.code(display_smiles, language=None)

    with col_meta:
        mw_text = f"{mw:.2f} g/mol" if isinstance(mw, (int, float)) else (str(mw) if mw else "N/A")
        st.markdown(
            f"""
            <div style="background-color:#FFFFFF;border:1px solid #E2E8F0;border-radius:8px;padding:1rem;">
                <div style="font-size:1.1rem;font-weight:600;color:#1A202C;text-transform:capitalize;">{compound_name}</div>
                <div style="margin-top:0.5rem;font-size:0.875rem;color:#4A5568;line-height:1.6;">
                    <strong>PubChem CID:</strong> {cid if cid else 'Not resolved'}<br/>
                    <strong>Molecular Formula:</strong> {formula}<br/>
                    <strong>Molecular Weight:</strong> {mw_text}<br/>
                    <strong>SMILES:</strong> <code>{display_smiles}</code>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
