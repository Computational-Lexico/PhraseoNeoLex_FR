# Guide d’annotation — French phraseological neology / 法语短语新词标注
Unit: normalized candidate surface type **in a specified target window**, supported by multiple dated occurrences. Not an ordinary token-level idiomaticity task. Labels must be assigned from linguistic and historical evidence, not the model’s score.

| Label | Definition |
|---|---|
| new_form | independently supported new multiword lexical unit in target interval; evidence of recurrent usage and phraseological cohesion, not just novel string |
| new_variant | new recurrent phraseological variant derived from an identifiable conventional expression; specify canonical_id, mechanism and contexts |
| new_sense | pre-existing multiword unit with a newly attested conventional interpretation; document earlier meaning, later meaning and chronological evidence |
| established | attested before target window in the relevant sense; inflection, normal syntactic freedom or conventional existing variant |
| free_combination | ordinary compositional sequence with no sufficient evidence of phraseological status |
| nonce_variant | occasional pun/creative formation without sufficient recurrent conventional use; retain for analysis but negative for established lexical innovation |
| noise | extraction, encoding, names if excluded by protocol, malformed text |
| uncertain | insufficient historical or semantic evidence, disagreements unresolved; excluded from supervised evaluation, count and report separately |

A term can exhibit more than one mechanism. For the prototype choose one primary label using a pre-registered hierarchy and note secondary mechanisms. Decide near-boundary cases consistently. The initial type-window task does not identify individual idiomatic usages within mixed-sense terms; collect additional sense annotation if needed.

## Required CSV fields
candidate_id, window, term come directly from frozen candidate pool. **Do not edit them**. family_id: stable human-adjudicated expression family across windows; group near variants, morphological variants, canonical forms and related innovation; the exact same term is also automatically grouped. canonical_id: catalog entry ID for new_variant (not a predicted index); if missing from reference, record an independent ID and note that retrieval evaluation cannot retrieve it. first_evidence_year: earliest independently verified evidence for the proposed new form/innovation/sense, within target period for positives; model's first observed year is not the answer. prior_evidence: document search for earlier attestations (reference sources, historical corpora, source dates, search terms and negative/positive findings). evidence: at least several dated occurrences with URL/source/doc ID, independent of generated examples, and adjudication. meaning: paraphrase or semantic change description, mandatory for new_sense. adjudication_note: decision reasoning, primary/secondary type, constructional and semantic constraints, lexicalization evidence.

## Sampling and agreement
Notebook 05 creates a stratified random queue by period, reference status, historical presence and document frequency, recording inclusion probability. Use the same frozen queue for two independent annotators. Do not treat screening score, lexical similarity or clusters as correct answers. Adjudicate and save an immutable gold file. Report exact agreement, Cohen kappa, class prevalence, uncertain/excluded cases and independent annotation cost. Include low-scoring negatives, familiar expressions with new senses and similar-form established controls. Annotating only highest-ranked items makes evaluation biased. Metrics in this implementation are conditional on the annotated pool; inclusion probabilities are recorded but no inverse-probability reweighting is implemented.

## Independent extraction recall
Select independently sampled raw passages across each period/source, exhaustively annotate qualifying innovations and verify their chronology; produce independent_positive_types.csv with window,term. The coverage command tests whether the independently identified types are in mining output. It does NOT estimate end-to-end span F1 or population precision. Do not derive independent gold from the candidate pool. Record difficult cases involving discontinuity, morphology, punctuation, sparse evidence and synonyms.

## Example only
“tourner la page virtuelle” is a constructed illustration in this project, not asserted to be a genuine neologism. A single humorous rewrite is nonce_variant; repeated conventionalized use may be a variant innovation after verification. A new interpretation with unchanged surface needs sense evidence from earlier and later documents, not arbitrary embedding thresholds.
