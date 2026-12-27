# Migration from existing projects
Source reviewed in prior conversation: https://github.com/Computational-Lexico/PhrasNeoLex README and notebook listing; local previous Step3_identification_fr.ipynb and OntoMWE-NLP.zip. The existing public organization is https://github.com/Computational-Lexico?tab=repositories. No repository was modified or all source repositories exhaustively audited.

| Original | New French-only approach |
|---|---|
| fr_all_2015_2025_tok_spacy.csv content_tok | strict CSV/date audit; raw content preferred, explicit tokenized fallback |
| idioms_merged_fr.txt | TXT catalog with verified snapshot date; undated excluded by default |
| remove stopwords then concatenate tokens; ngram OOV status new | actual contiguous spans incl. internal function words; keep known and OOV; candidate priority only |
| frequency, doc frequency | period-specific token-normalized counts, document/source dispersion, persistence, source-matched growth |
| RapidFuzz token_sort_ratio 90 | character TF-IDF top-K and contextual retrieval, no hard variant label |
| similarity threshold .80 -> variant/new_semantic | context + lexical features and independent gold; no fixed semantic threshold |
| means of whole tokenized articles | target-subword and surrounding-context pooling; matched historical/target usages |
| independent KMeans cluster-count rule | joint clustering, APD, JS, permutations, multiple-testing correction, manual validation |
| OntoPhraseology-MWEs FR graph | eligible catalog gloss/pivots/categories, form-only control and actual retrieval test |
| OntoMWE-NLP | distinct VMWE/PARSEME system retained, optional dependency features here; no claim that VMWE labels prove neology |

Input schema, run provenance and exact offsets documented in README. Prior reference lists may include mismatched/new expressions and are not automatically verified pre-2015. Never infer reference year from the project name. Correct source dates and original text first. The original source notebook and user corpora are not redistributed.
