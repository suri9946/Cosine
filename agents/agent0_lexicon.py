"""Static, offline scientific vocabulary for Agent 0.

Everything here is a closed, reviewed table.  Agent 0 uses it only to *recognize
terms that are present in the user's query*; it is never a source of compounds
that the user did not write.  No network, no model, no file access.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class DrugEntry:
    canonical: str
    synonyms: tuple[str, ...] = ()   # verified chemical / generic synonyms
    brands: tuple[str, ...] = ()     # verified trade names


# Verified synonym table.  A name found in a query maps to ``canonical`` only
# through this table.  Ambiguous abbreviations are deliberately NOT here.
DRUG_ENTRIES: tuple[DrugEntry, ...] = (
    DrugEntry("aspirin", ("acetylsalicylic acid",)),
    DrugEntry("paracetamol", ("acetaminophen", "apap", "n-acetyl-p-aminophenol"), ("tylenol",)),
    DrugEntry("ibuprofen", (), ("advil", "motrin")),
    DrugEntry("naproxen", (), ("aleve", "naprosyn")),
    DrugEntry("diclofenac", (), ("voltaren",)),
    DrugEntry("indomethacin", ("indometacin",)),
    DrugEntry("celecoxib", (), ("celebrex",)),
    DrugEntry("triflusal", ("2-acetyloxy-4-(trifluoromethyl)benzoic acid",)),
    DrugEntry("metformin", (), ("glucophage",)),
    DrugEntry("atorvastatin", (), ("lipitor",)),
    DrugEntry("omeprazole", (), ("prilosec",)),
    DrugEntry("amoxicillin"),
    DrugEntry("ciprofloxacin"),
    DrugEntry("warfarin", (), ("coumadin",)),
    DrugEntry("insulin"),
    DrugEntry("morphine"),
    DrugEntry("codeine"),
    DrugEntry("caffeine"),
    DrugEntry("dopamine"),
    DrugEntry("serotonin"),
    DrugEntry("epinephrine", ("adrenaline",)),
    DrugEntry("lidocaine", ("lignocaine",)),
    DrugEntry("fluoxetine", (), ("prozac",)),
    DrugEntry("loratadine", (), ("claritin",)),
    DrugEntry("cetirizine", (), ("zyrtec",)),
    DrugEntry("losartan"),
    DrugEntry("lisinopril"),
    DrugEntry("amlodipine"),
    DrugEntry("sildenafil", (), ("viagra",)),
    DrugEntry("dexamethasone"),
    DrugEntry("prednisone"),
    DrugEntry("azithromycin"),
    DrugEntry("tamoxifen"),
    DrugEntry("cisplatin"),
    DrugEntry("doxorubicin"),
    DrugEntry("imatinib"),
    DrugEntry("remdesivir"),
    DrugEntry("paclitaxel"),
    DrugEntry("furosemide"),
    DrugEntry("gabapentin"),
    DrugEntry("sertraline"),
    DrugEntry("clopidogrel"),
    DrugEntry("curcumin"),
    DrugEntry("resveratrol"),
    DrugEntry("quercetin"),
    DrugEntry("baclofen"),
)

# surface form (lower-case) -> (canonical, relation)   relation: canonical | synonym | brand
SURFACE_TO_CANONICAL: dict[str, tuple[str, str]] = {}
for _entry in DRUG_ENTRIES:
    SURFACE_TO_CANONICAL[_entry.canonical] = (_entry.canonical, "canonical")
    for _name in _entry.synonyms:
        SURFACE_TO_CANONICAL[_name.casefold()] = (_entry.canonical, "synonym")
    for _name in _entry.brands:
        SURFACE_TO_CANONICAL[_name.casefold()] = (_entry.canonical, "brand")


def verified_synonyms(surface: str) -> list[str]:
    """Other verified names for the entity written as ``surface`` (excluding itself)."""
    hit = SURFACE_TO_CANONICAL.get(surface.casefold())
    if hit is None:
        return []
    canonical = hit[0]
    entry = next(item for item in DRUG_ENTRIES if item.canonical == canonical)
    names = [entry.canonical, *entry.synonyms, *entry.brands]
    return [name for name in names if name.casefold() != surface.casefold()]


# Abbreviations/terms that must never be silently resolved.
AMBIGUOUS_TERMS: dict[str, tuple[str, ...]] = {
    "asa": ("aspirin (acetylsalicylic acid)", "American Society of Anesthesiologists class", "amino-salicylic acid"),
    "ppi": ("proton pump inhibitor (drug class)", "protein-protein interaction"),
    "ace": ("angiotensin-converting enzyme", "acetate"),
}

# Drug classes: not compounds.
DRUG_CLASS_TERMS: tuple[str, ...] = (
    "nsaids", "nsaid", "statins", "statin", "opioids", "opioid", "antibiotics", "antibiotic",
    "beta blockers", "beta blocker", "ace inhibitors", "ace inhibitor", "benzodiazepines",
    "benzodiazepine", "corticosteroids", "corticosteroid", "anticoagulants", "anticoagulant",
)

# Words that are never compound names.
NON_COMPOUND_WORDS: frozenset[str] = frozenset({
    "what", "is", "the", "of", "for", "a", "an", "and", "or", "in", "on", "to",
    "with", "does", "do", "how", "why", "when", "where", "which", "who",
    "molecular", "formula", "structure", "structures", "chemical", "properties",
    "property", "weight", "smiles", "iupac", "inchikey", "2d", "3d", "show",
    "me", "give", "find", "explain", "describe", "tell", "about", "look", "like",
    "drug", "drugs", "compound", "compounds", "medication", "medicine", "active",
    "inactive", "ingredients", "ingredient", "mechanism", "action", "metabolism",
    "toxicity", "overdose", "safety", "formulation", "hypothesis", "adding",
    "group", "improves", "improved", "reduces", "increases", "decreases",
    "causes", "liver", "damage", "activity", "anti", "inflammatory", "pain",
    "reliever", "are", "there", "can", "could", "this", "that", "it", "its",
    "primary", "basic", "summary", "label", "question", "topic", "absent",
    "outcomes", "something", "interesting", "compare", "compared", "versus",
    "demonstrate", "between", "available", "known", "adverse", "effects",
    "effect", "information", "particular", "two", "work", "combined", "produces",
    "pharmacological", "experimental", "results", "whether", "clinical",
    "molecule", "molecules", "fluorine", "fluorination", "fluorinated",
    "metabolic", "stability", "binding", "affinity", "pharmacokinetic",
    "pharmacokinetics", "introduce", "introducing", "incorporate",
    "incorporating", "substitute", "substituting", "replace", "replacing",
    "improve", "improving", "benefit", "benefits", "outcome", "research",
    "scientific", "lead", "scaffold", "parent", "derivative", "analog", "analogue",
    "agent", "agents", "candidate", "candidates", "series", "class", "one",
    "another", "same", "other", "different", "new", "novel", "existing",
})

# Generic nouns that stand for "some molecule" and so never name a parent.
GENERIC_TARGET_WORDS: frozenset[str] = frozenset({
    "molecule", "molecules", "compound", "compounds", "drug", "drugs", "scaffold",
    "lead", "candidate", "candidates", "agent", "agents", "structure", "structures",
    "analog", "analogue", "derivative", "series", "it", "them", "this", "that",
    "medication", "medicine", "ligand", "ligands", "inhibitor", "inhibitors",
})


@dataclass(frozen=True)
class ModificationSpec:
    name: str                 # canonical modification (process) name
    group: str                # canonical functional group
    process_re: str           # process words: fluorination / fluorinated ...
    group_re: str             # group words as a user writes them
    default_operation: str    # addition | removal | transformation


MODIFICATIONS: tuple[ModificationSpec, ...] = (
    ModificationSpec("fluorination", "fluorine", r"fluorinat(?:e|es|ed|ing|ion)", r"fluorines?|fluoro|fluorides?|trifluoromethyl|cf3|cf₃", "addition"),
    ModificationSpec("chlorination", "chlorine", r"chlorinat(?:e|es|ed|ing|ion)", r"chlorines?|chloro|chlorides?", "addition"),
    ModificationSpec("bromination", "bromine", r"brominat(?:e|es|ed|ing|ion)", r"bromines?|bromo|bromides?", "addition"),
    ModificationSpec("iodination", "iodine", r"iodinat(?:e|es|ed|ing|ion)", r"iodines?|iodo|iodides?", "addition"),
    ModificationSpec("halogenation", "halogen", r"halogenat(?:e|es|ed|ing|ion)", r"halogens?|halides?", "addition"),
    ModificationSpec("methylation", "methyl", r"methylat(?:e|es|ed|ing|ion)", r"methyls?|methyl\s+groups?", "addition"),
    ModificationSpec("ethylation", "ethyl", r"ethylat(?:e|es|ed|ing|ion)", r"ethyls?", "addition"),
    ModificationSpec("alkylation", "alkyl", r"alkylat(?:e|es|ed|ing|ion)", r"alkyls?", "addition"),
    ModificationSpec("hydroxylation", "hydroxyl", r"hydroxylat(?:e|es|ed|ing|ion)", r"hydroxyls?|hydroxy", "addition"),
    ModificationSpec("acetylation", "acetyl", r"acetylat(?:e|es|ed|ing|ion)", r"acetyls?", "addition"),
    ModificationSpec("deacetylation", "acetyl", r"deacetylat(?:e|es|ed|ing|ion)", r"acetyls?", "removal"),
    ModificationSpec("demethylation", "methyl", r"demethylat(?:e|es|ed|ing|ion)", r"methyls?", "removal"),
    ModificationSpec("esterification", "ester", r"esterifi(?:es|ed|cation|cations)|esterify(?:ing)?", r"esters?", "addition"),
    ModificationSpec("amidation", "amide", r"amidat(?:e|es|ed|ing|ion)", r"amides?", "addition"),
    ModificationSpec("sulfonation", "sulfonyl", r"sulfonat(?:e|es|ed|ing|ion)", r"sulfonyls?|sulfonic", "addition"),
    ModificationSpec("nitration", "nitro", r"nitrat(?:e|es|ed|ing|ion)", r"nitro", "addition"),
    ModificationSpec("glycosylation", "glycosyl", r"glycosylat(?:e|es|ed|ing|ion)", r"glycosyl|sugar", "addition"),
    ModificationSpec("pegylation", "polyethylene glycol", r"pegylat(?:e|es|ed|ing|ion)", r"peg|polyethylene\s+glycol", "addition"),
    ModificationSpec("deuteration", "deuterium", r"deuterat(?:e|es|ed|ing|ion)", r"deuterium", "addition"),
    ModificationSpec("prodrug formation", "prodrug moiety", r"prodrugs?", r"prodrug\s+moiety", "transformation"),
)

# Pharmacological endpoint vocabulary (longest phrases first when matching).
ENDPOINT_TERMS: tuple[str, ...] = (
    "anti-inflammatory activity", "anti-inflammatory", "analgesic", "antipyretic",
    "metabolic stability", "binding affinity", "pharmacokinetic properties",
    "pharmacokinetics", "dissolution", "bioavailability", "stability", "solubility",
    "hepatotoxicity", "nephrotoxicity", "cardiotoxicity", "platelet aggregation",
    "antiplatelet", "glucose absorption", "pain relief", "toxicity", "efficacy",
    "potency", "selectivity", "half-life",
)

TARGET_TERMS: tuple[str, ...] = (
    "cox-1", "cox-2", "cyclooxygenase", "nf-kb", "nf-kappab", "ampk",
    "cyp2e1", "cyp3a4", "cyp2c9", "prostaglandin", "thromboxane",
    "napqi", "glutathione", "ugt", "sult", "pgi2", "tnf-alpha",
)

CONTEXT_TERMS: tuple[str, ...] = (
    "in vitro", "in vivo", "clinical trial", "randomized", "mice", "mouse",
    "rats", "rat", "human", "humans", "hepatocytes", "hepatocyte", "macrophage",
    "macrophages", "zebrafish", "overdose", "oral", "intravenous",
    "dose", "ic50", "ec50", "ld50", "cell line", "patients",
)

# Direction cue stems -> canonical direction.
DIRECTION_CUES: tuple[tuple[str, str], ...] = (
    (r"improv(?:e|es|ed|ing|ement|ements)", "improve"),
    (r"enhanc(?:e|es|ed|ing|ement|ements)", "improve"),
    (r"boost(?:s|ed|ing)?", "improve"),
    (r"increas(?:e|es|ed|ing)", "increase"),
    (r"elevat(?:e|es|ed|ing)", "increase"),
    (r"rais(?:e|es|ed|ing)", "increase"),
    (r"higher|greater|stronger", "increase"),
    (r"decreas(?:e|es|ed|ing)", "decrease"),
    (r"reduc(?:e|es|ed|ing|tion)", "decrease"),
    (r"lower(?:s|ed|ing)?", "decrease"),
    (r"diminish(?:es|ed|ing)?", "decrease"),
    (r"attenuat(?:e|es|ed|ing)", "decrease"),
    (r"suppress(?:es|ed|ing)?", "decrease"),
    (r"inhibit(?:s|ed|ing)?", "decrease"),
    (r"worsen(?:s|ed|ing)?", "worsen"),
    (r"impair(?:s|ed|ing)?", "worsen"),
    (r"exacerbat(?:e|es|ed|ing)", "worsen"),
    (r"aggravat(?:e|es|ed|ing)", "worsen"),
    (r"degrad(?:e|es|ed|ing)", "worsen"),
    (r"(?:affect|alter|change)s?", "no_effect_candidate"),
)
NEGATION_WINDOW = re.compile(
    r"(?:\bnot\b|n['’]t\b|\bno\b|\bnever\b|\bfails?\s+to\b|\bfailed\s+to\b|\bunable\s+to\b|\bwithout\b|\bcannot\b|\bneither\b|\bnor\b)[\w\s,'’-]{0,24}$",
    re.IGNORECASE,
)

COMPARISON_MARKERS = (
    r"compared\s+(?:with|to)", r"relative\s+to", r"versus", r"vs\.?", r"better\s+than",
    r"superior\s+to", r"more\s+(?:potent|effective|active)\s+than", r"less\s+toxic\s+than",
    r"than",
)
