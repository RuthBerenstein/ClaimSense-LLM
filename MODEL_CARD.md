# Model Card: ClaimSense-LLM (LoRA adapter)

- **Base model:** meta-llama/Llama-3.1-8B-Instruct
- **Method:** QLoRA (4-bit NF4, r=16, alpha=32), 1 epoch
- **Training data:** 1,000 synthetic instruction examples (FNOL extraction, coverage reasoning, fraud signals), generated with seed 42
- **Maximum training sequence length:** 512 tokens
- **Training environment:** Google Colab, T4 GPU

- **Intended use:** Decision support for P&C claims adjusters and insurance analytics teams.
- **Out of scope:** Automated claim denial, underwriting decisions, legal advice, use on real PII without governance.
- **Limitations:** Trained on synthetic templates; real-world notes are messier. Policy clauses are simplified and do not reflect any specific insurer's wording.
- **Ethical considerations:** Fraud indicators may correlate with protected attributes; audit for disparate impact before deployment. Human review is mandatory.
- **Evaluation:** See README section 7 and `src/evaluate.py`.

