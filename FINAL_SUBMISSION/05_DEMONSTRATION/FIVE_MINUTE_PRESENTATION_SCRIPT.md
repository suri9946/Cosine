# Five-Minute COSIN Presentation Script

1. **Problem (30 s):** Scientific answers from language models can be difficult to trace, can confuse source mentions with findings, and can omit uncertainty.
2. **Motivation (30 s):** COSIN connects retrieval, claim interpretation, independent literature search and a separate review gate so outputs carry sources and limitations.
3. **Architecture (70 s):** Agent 0 routes; Agent 1 retrieves evidence; Agent 2 drafts evidence-linked claims; Agent 3 performs independent and counter-evidence searches; Agent 4 reviews claim-to-source alignment and applies an administrative decision. The workflow can abstain.
4. **Technology (30 s):** Python, Streamlit, Ollama, ChemLLM 7B Q4, llama3.2:3b, PubChem, PubMed, Europe PMC and DailyMed adapters. No new model was trained.
5. **Method/results (80 s):** Show saved Q001 formula retrieval (14.439 s in the recorded run) and latest Q003 abstention (108.687 s). Q003 Agent 2 could not produce an eligible comparator finding, so Agent 4 did not run. Earlier Q003 took 385.903 s and a later run 266.471 s; configurations/source snapshots differ, so this is an operational history, not a controlled causal claim.
6. **Limits/future work (50 s):** Queries are development cases, expert scientific labels are absent, baseline comparison runs are not yet recorded, and historical RAM/VRAM metrics are unavailable. Next work is domain-reviewed labels and matched baseline runs under a frozen manifest.

Do not describe RS/DS as accuracy or call the historical timing changes proof that a specific fix caused improvement.
