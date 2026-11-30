# Success and failure cases

Fitness is the original DMS score. The reference has no measured fitness in the assay archive.

## Case 1 · V163A:S175R

Model-only round 1, locked rank 14, predicted 3.951515, experimental 4.107867422. [Experimental record](../../../evolution/stage6-deepseek-seed42/model_only/round_1/experimental_feedback.json)

Standard LLM round 1, locked rank 10, predicted 3.951515, experimental 4.107867422. [Experimental record](../../../evolution/stage6-deepseek-seed42/llm_agent/round_1/experimental_feedback.json)

R1:H3 executed Match at least 1 mutated sites from [146, 38, 163]. Also match at least one exact substitution from [N146D, T38A, V163A]. Total reference-relative mutation count <= 5. Rules none. [Decision trace](../../../evolution/stage6-deepseek-seed42/llm_agent/round_1/agent_trace.json)

The critic recorded “Background dependence from the other substitution; candidate fluorescence is unknown.”

`V163A` has BLOSUM62 +0, hydropathy delta -2.4, Grantham volume delta -53, charge category unchanged and polarity `nonpolar` → `nonpolar`. The initial history has 65 variants at this site and 44 with this exact replacement. Exact-count matched delta is +0.7385. Independent initial single-mutant fitness is unavailable.

`S175R` has BLOSUM62 -1, hydropathy delta -3.7, Grantham volume delta +92, charge category neutral → positive and polarity `polar` → `polar`. The initial history has 68 variants at this site and 5 with this exact replacement. Exact-count matched delta is unavailable. Independent initial single-mutant fitness is 3.73173411327.

The exact V163A substitution satisfies the site's any-one clause. The Standard Agent discovered the same variant as Model-only, with the same starting Ridge prediction. Both paths improved over the initial best by 0.077023415. The observed V163A association remains background-dependent.

## Case 2 · K156E:Q184L

Knowledge-enhanced LLM round 1, locked rank 13, predicted 3.750641, experimental 4.096810397. [Experimental record](../../../evolution/stage6-deepseek-seed42/knowledge_agent/round_1/experimental_feedback.json)

R1:H2 executed Full-sequence Hamming distance <= 2 from any parent [34dd36f737828c332f434814736486930ff7f02edc149e5b35e3bfd457330c41]. Total reference-relative mutation count <= 4. Rules K06, K05. [Decision trace](../../../evolution/stage6-deepseek-seed42/knowledge_agent/round_1/agent_trace.json)

Parent `K158R:Q184L` had observed fitness 3.991149. The full-sequence Hamming distance is 2.

The critic recorded “Charge reversal and polarity/hydropathy flags; background dependence may weaken transfer from the parent.”

`K156E` has BLOSUM62 +1, hydropathy delta +0.4, Grantham volume delta -36, charge category positive → negative and polarity `polar` → `polar`. The initial history has 108 variants at this site and 38 with this exact replacement. Exact-count matched delta is +0.2800. Independent initial single-mutant fitness is unavailable.

`Q184L` has BLOSUM62 -2, hydropathy delta +7.3, Grantham volume delta +26, charge category unchanged and polarity `polar` → `nonpolar`. The initial history has 43 variants at this site and 9 with this exact replacement. Exact-count matched delta is unavailable. Independent initial single-mutant fitness is unavailable.

Only the knowledge arm selected this variant. It changes position 156 and reverts the parent's replacement at 158 while retaining Q184L, meeting the allowed Hamming distance of two. The compound variant's fluorescence provides no isolated evidence for the charge reversal K156E.

## Case 3 · Y39N:K158R

Knowledge-enhanced LLM round 2, locked rank 11, predicted 3.651695, experimental 4.056359830. [Experimental record](../../../evolution/stage6-deepseek-seed42/knowledge_agent/round_2/experimental_feedback.json)

R2:H1 executed Full-sequence Hamming distance <= 2 from any parent [34dd36f737828c332f434814736486930ff7f02edc149e5b35e3bfd457330c41]. Total reference-relative mutation count <= 4. Rules K06, K05. [Decision trace](../../../evolution/stage6-deepseek-seed42/knowledge_agent/round_2/agent_trace.json)

Parent `K158R:Q184L` had observed fitness 3.991149. The full-sequence Hamming distance is 2.

The critic recorded “Y39N carries polarity and volume flags; K158R is a conservative change. Historical parent association is observational and background-dependent.”

`Y39N` has BLOSUM62 -2, hydropathy delta -2.2, Grantham volume delta -80, charge category neutral_context_dependent → neutral and polarity `polar` → `polar`. The initial history has 41 variants at this site and 8 with this exact replacement. Exact-count matched delta is unavailable. Independent initial single-mutant fitness is unavailable.

`K158R` has BLOSUM62 +2, hydropathy delta -0.6, Grantham volume delta +5, charge category unchanged and polarity `polar` → `polar`. The initial history has 94 variants at this site and 36 with this exact replacement. Exact-count matched delta is +0.3374. Independent initial single-mutant fitness is unavailable.

It shares K158R with the selected parent, changes position 39 and reverts the parent's replacement at 184. It scored above the initial best and below the knowledge arm's existing record from round 1.

## Case 4 · Q184P

Knowledge-enhanced LLM round 2, locked rank 15, predicted 3.625004, experimental 1.301065186. [Experimental record](../../../evolution/stage6-deepseek-seed42/knowledge_agent/round_2/experimental_feedback.json)

R2:H1 executed Full-sequence Hamming distance <= 2 from any parent [34dd36f737828c332f434814736486930ff7f02edc149e5b35e3bfd457330c41]. Total reference-relative mutation count <= 4. Rules K06, K05. [Decision trace](../../../evolution/stage6-deepseek-seed42/knowledge_agent/round_2/agent_trace.json)

Parent `K158R:Q184L` had observed fitness 3.991149. The full-sequence Hamming distance is 2.

The critic recorded “Q184P carries polarity, volume and special-context flags. Historical parent association is observational and background-dependent.”

`Q184P` has BLOSUM62 -1, hydropathy delta +1.9, Grantham volume delta -52.5, charge category unchanged and polarity `polar` → `nonpolar`. The initial history has 43 variants at this site and 1 with this exact replacement. Exact-count matched delta is unavailable. Independent initial single-mutant fitness is unavailable.

The error was +2.323938629, with absolute error 2.323938629. The critic flagged polarity, volume and special-residue context via K04 and K07 before measurement. Those risk flags left the ranking unchanged under the locked policy.

The Stage 6 Ridge uses reference-position one-hot additive effects without explicit background interaction terms. The proline replacement is a plausible context-dependent risk. The assay result provides no evidence for a specific structural mechanism.

Round 3 received the case in recent feedback (True) and retained the parent search. An accepted hypothesis directly cited this case (False).

## Case 5 · Feedback-generated combination hypothesis

Round 1 measured `K156E:Q184L` at 4.096810397. Round 2 proposed R2:H3, anchored on that observation. Match at least 2 exact substitutions from [K156E, Q184L]. Total reference-relative mutation count <= 4. The filter returned 2 candidates and selected 0. The trace preserves competition for a shared Ridge-ranked top 20. Individual scores for the unselected matches are unavailable in the archive. [Round 2 trace](../../../evolution/stage6-deepseek-seed42/knowledge_agent/round_2/agent_trace.json)

Round 3 retained the search as R3:H3 and measured both selected candidates. [Round 3 trace](../../../evolution/stage6-deepseek-seed42/knowledge_agent/round_3/agent_trace.json)

`K107R:K156E:Q184L:V219D`, locked rank 12, predicted 3.576454, experimental 3.434218188, elite False.

`S28G:H77R:K156E:Q184L`, locked rank 18, predicted 3.565395, experimental 3.682907504, elite False.

The query required both named substitutions. The previously measured parent had left the pool, and the additional substitutions had no explicit evidence requirement. The measured backgrounds lack factorial or matched experiments needed to estimate additivity or synergy.

## Case 6 · Unavailable single-mutant combination

Match at least 2 exact substitutions from [L44M, D234Y, G4A, G232A]. Total reference-relative mutation count <= 4. The four independent initial single observations were `L44M` 3.8287, `D234Y` 3.8264, `G4A` 3.8189, `G232A` 3.7994.

The combination had zero matches in all three rounds even before the total-mutation cap. The full search union already exceeded budget in each round, so the within-round shortfall signal never fired. Later prompts recorded zero matches in the previous hypothesis outcomes. The accepted decisions cited lack of experimental measurements and retained the query. The subsequent constraints and deeper rationale remain observable only through the logged decisions. Future iterations could return per-hypothesis availability before ranking and request a separately verifiable revision for zero matches.

R1:H1 · new, 0 matches. First round of the experiment. [Trace](../../../evolution/stage6-deepseek-seed42/llm_agent/round_1/agent_trace.json)

R2:H3 · retain, 0 matches. Unresolved with no measurements; retain same strategy and parameters. [Trace](../../../evolution/stage6-deepseek-seed42/llm_agent/round_2/agent_trace.json)

R3:H3 · retain, 0 matches. Unresolved with zero matched variants; retaining the same strategy and parameters as required. [Trace](../../../evolution/stage6-deepseek-seed42/llm_agent/round_3/agent_trace.json)
