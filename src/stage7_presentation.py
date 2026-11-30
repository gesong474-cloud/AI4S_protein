"""Evidence-linked case studies and reporting for the frozen GFP benchmark."""

from collections import Counter

from evolution_files import METHODS, load_csv, load_json, save_csv, save_json
from features import ID
from mutation_designer import hamming_distance
from stage7_metrics import DISPLAY, summarize
from stage7_figures import FIGURE_FILES, figures


def markdown(path, lines):
    path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8", newline="\n")


def source_link(run, method, number, file):
    return f"../../../evolution/{run.name}/{method}/round_{number}/{file}"


def attributed(records, hypothesis_id):
    return [row for row in records if hypothesis_id in row["hypothesis_ids"]]


def scientific_decisions(run, traces, earlier, records, initial, protocol):
    stage6, utilization, site_choices = [], [], []
    saved = load_json(run / "agent_strategy_evolution.json")
    saved_hypothesis = {(r["method"], int(r["round"]), r["hypothesis_id"]): r
                        for r in load_csv(run / "hypothesis_feedback.csv")}
    rows_by_id = {row[ID]: row for row in initial + records}
    stage_round_metrics = {(x["method"], int(x["round"])): x for x in load_csv(run / "round_metrics.csv")}
    fallback_records = {(x["method"], x["round"], x["selection_source"]): x
                        for x in load_csv(run / "fallback_performance.csv")}
    prior_rounds = {name: set() for name in METHODS[2:]}
    for (method, number), trace in traces.items():
        search = trace["search_summary"]
        final = search["attempts"][-1]
        outcomes = {item["hypothesis_id"]: item for item in final["candidate_counts_by_hypothesis"]}
        proposals = final["validated_hypotheses"]
        if proposals != saved[method][number-1]["hypotheses"]:
            raise ValueError(f"Proposal ledger mismatch for {method}/{number}")
        batch = [row for row in records if row["method"] == method and row["round"] == number]
        for origin in ("fallback", "hypothesis"):
            chosen = [row for row in batch if row["selection_source"] == origin]
            if int(fallback_records[method, str(number), origin]["n"]) != len(chosen):
                raise ValueError(f"Disclosed selection-source counts differ for {method}/{number}/{origin}")
        ids = {row["hypothesis_id"] for row in proposals}
        if not set().union(*(set(row["hypothesis_ids"]) for row in batch)).issubset(ids):
            raise ValueError(f"Unknown hypothesis attribution for {method}/{number}")
        for h in proposals:
            key = h["hypothesis_id"]
            if h["previous_hypothesis_id"] is not None and h["previous_hypothesis_id"] not in prior_rounds[method]:
                raise ValueError(f"Unexpected hypothesis ancestry for {method}/{key}")
            obs = attributed(batch, key)
            stats = summarize(obs, protocol["thresholds"])
            n_match = outcomes[key]["matched_count"]
            prior = saved_hypothesis[method, number, key]
            if int(prior["evaluated_count"]) != len(obs) or int(prior["matched_count"]) != n_match:
                raise ValueError(f"Attribution counts differ for {method}/{key}")
            stage6.append({"method": method, "round": number, **h, "knowledge_evidence_ids": h.get("knowledge_evidence_ids", []),
                           "applied_rule_ids": h.get("applied_rule_ids", []), "biological_rationale": h.get("biological_rationale"),
                           "knowledge_based_risks": h.get("knowledge_based_risks"), "matched_count": n_match,
                           "before_mutation_cap": outcomes[key].get("matched_before_mutation_cap"),
                           "unmatched_reason": outcomes[key]["failure_reason"], "selected_count": len(obs),
                           "experimental_status": "measured_candidates" if obs else ("unavailable_no_match" if not n_match else "matched_but_unmeasured"),
                           "experimental_mean": stats["mean"], "experimental_max": stats["max"],
                           "elite_count": stats["elite_count"], "elite_rate": stats["elite_rate"],
                           "recommendation_ids": [row[ID] for row in obs],
                           "source_log": source_link(run, method, number, "agent_trace.json")})
        prior_rounds[method] = ids
        metric = stage_round_metrics[method, number]
        utilization.append({"method": method, "round": number, "hypotheses": len(proposals),
                            "no_match": sum(not item["matched_count"] for item in outcomes.values()),
                            "measured_hypotheses": sum(bool(attributed(batch, key)) for key in ids),
                            "multi_hypothesis_observations": sum(len(row["hypothesis_ids"]) > 1 for row in batch),
                            "pool_size": search["usable_pool_size"], "union_matched": search["deduplicated_matches"],
                            "coverage": search["coverage_fraction"], "scored": search["total_scored"],
                            "search_revisions": search["search_revisions"], "fallback": search["fallback"]["selected"],
                            "api_calls": int(metric["api_calls"]), "failed_calls": int(metric["failed_calls"]),
                            "tokens": int(metric["tokens"]), "api_seconds": float(metric["api_elapsed_seconds"]),
                            "runtime_seconds": float(metric["pre_oracle_seconds"]) + float(metric["post_lock_seconds"])})
    history = {"Stage 6": [(row["method"], row) for row in stage6]}
    for stage, arms in earlier.items():
        history[stage] = [(method, h) for method, trace in arms.items()
                          for h in trace["search_summary"]["attempts"][-1]["validated_hypotheses"]]
    for stage, items in history.items():
        for method, h in items:
            params = h["strategy_parameters"]
            explicit = set(params.get("target_positions", []))
            explicit.update(int(token[1:-1]) for token in params.get("preferred_substitutions", []))
            parent = {int(token[1:-1]) for key in params.get("parent_variant_ids", []) if key in rows_by_id
                      for token in rows_by_id[key]["mutant"].split(":")}
            site_choices.append({"stage": stage, "method": method, "hypothesis_id": h["hypothesis_id"],
                                 "explicit_positions": sorted(explicit), "parent_positions": sorted(parent)})
    return stage6, utilization, site_choices


def build_cases(directory, records, initial, traces, hypotheses, assoc, singles, annotator, thresholds, run):
    hyp_lookup = {(h["method"], h["hypothesis_id"]): h for h in hypotheses}
    known = {r[ID]: r for r in initial}
    case_info = []
    names = ("V163A:S175R", "K156E:Q184L", "Y39N:K158R", "Q184P")
    texts = ["# Success and failure cases", "",
             "Fitness is the original DMS score. The reference has no measured fitness in the assay archive.", ""]
    for index, name in enumerate(names, start=1):
        chosen = [row for row in records if row["mutant"] == name]
        case = {"case": index, "name": name, "observations": [], "chemistry": [], "initial_sites": {}}
        tokens = name.split(":")
        case["chemistry"] = [annotator.substitution(token) for token in tokens]
        for token in tokens:
            pos = int(token[1:-1])
            case["initial_sites"][str(pos)] = {
                "initial_site_variant_count": sum(any(int(t[1:-1]) == pos for t in r["mutant"].split(":")) for r in initial),
                "exact_substitution_stats": assoc.get(token), "independent_single_fitness": singles.get(token),
                "other_initial_singles_at_site": {t: score for t, score in sorted(singles.items()) if int(t[1:-1]) == pos}}
        texts += [f"## Case {index} · {name}", ""]
        for row in chosen:
            method, number = row["method"], row["round"]
            hypotheses_used = [hyp_lookup[method, key] for key in row["hypothesis_ids"]]
            parent_records = []
            for h in hypotheses_used:
                for pid in h["strategy_parameters"].get("parent_variant_ids", []):
                    parent = known.get(pid) or next(r for r in records if r[ID] == pid and r["method"] == method and r["round"] < number)
                    parent_records.append({"hypothesis_id": h["hypothesis_id"], ID: pid, "mutant": parent["mutant"],
                                           "sequence": parent["sequence"], "fitness": float(parent.get("fitness", parent.get("experimental_fitness"))),
                                           "hamming_distance": hamming_distance(row["sequence"], parent["sequence"]),
                                           "executable_search": h["executable_search"]})
            review = next((item for item in traces.get((method, number), {}).get("scientific_reviews", []) if item[ID] == row[ID]), None)
            ref = source_link(run, method, number, "experimental_feedback.json")
            prior_best = max([thresholds["initial_best"]] + [r["experimental_fitness"] for r in records
                             if r["method"] == method and r["round"] < number])
            case["observations"].append({**row, "experimental_path": ref, "hypotheses": hypotheses_used,
                                         "parent_records": parent_records, "critic_review": review,
                                         "change_over_initial_best": row["experimental_fitness"]-thresholds["initial_best"],
                                         "prior_cumulative_best": prior_best,
                                         "improves_cumulative_best": row["experimental_fitness"] > prior_best})
            pred = f'{row["predicted_fitness"]:.6f}' if row["predicted_fitness"] is not None else "NA"
            texts += [f'{DISPLAY[method]} round {number}, locked rank {row["rank"]}, predicted {pred}, '
                      f'experimental {row["experimental_fitness"]:.9f}. [Experimental record]({ref})', ""]
            for h in hypotheses_used:
                texts += [f'{h["hypothesis_id"]} executed {h["executable_search"]} Rules {", ".join(h["applied_rule_ids"]) or "none"}. '
                          f'[Decision trace]({h["source_log"]})', ""]
            for parent in parent_records:
                texts += [f'Parent `{parent["mutant"]}` had observed fitness {parent["fitness"]:.6f}. '
                          f'The full-sequence Hamming distance is {parent["hamming_distance"]}.', ""]
            if review:
                texts += [f'The critic recorded “{review["potential_risks"]}”', ""]
        for item in case["chemistry"]:
            token = item["substitution"]
            support = case["initial_sites"][str(item["position"])]
            exact = support["exact_substitution_stats"] or {}
            delta = exact.get("matched_delta")
            texts += [f'`{token}` has BLOSUM62 {item["blosum62"]:+d}, hydropathy delta {item["delta_hydropathy"]:+g}, '
                      f'Grantham volume delta {item["delta_volume"]:+g}, charge category {item["charge_change_category"]} '
                      f'and polarity `{item["wt_polarity"]}` → `{item["alt_polarity"]}`. '
                      f'The initial history has {support["initial_site_variant_count"]} variants at this site and {exact.get("n", 0)} with this exact replacement. '
                      f'Exact-count matched delta is {f"{delta:+.4f}" if delta is not None else "unavailable"}. '
                      f'Independent initial single-mutant fitness is {support["independent_single_fitness"] if token in singles else "unavailable"}.', ""]
        if index == 1:
            texts += ["The exact V163A substitution satisfies the site's any-one clause. The Standard Agent discovered the same variant "
                      "as Model-only, with the same starting Ridge prediction. Both paths improved over the initial best by "
                      f'{case["observations"][0]["change_over_initial_best"]:.9f}. The observed V163A association remains background-dependent.', ""]
        elif index == 2:
            texts += ["Only the knowledge arm selected this variant. It changes position 156 and reverts the parent's replacement at 158 "
                      "while retaining Q184L, meeting the allowed Hamming distance of two. The compound variant's fluorescence provides "
                      "no isolated evidence for the charge reversal K156E.", ""]
        elif index == 3:
            texts += ["It shares K158R with the selected parent, changes position 39 and reverts the parent's replacement at 184. "
                      "It scored above the initial best and below the knowledge arm's existing record from round 1.", ""]
        else:
            item = case["observations"][0]
            later = traces["knowledge_agent", 3]["recent_experimental_feedback"]
            case["round3_available"] = any(r[ID] == item[ID] for r in later["recent_measurements"])
            case["round3_directly_cited"] = any(item["evidence_id"] in h["decision_evidence_ids"] or
                                               item["evidence_id"] in h["supporting_evidence"]
                                               for h in hypotheses if h["method"] == "knowledge_agent" and h["round"] == 3)
            case["round3_failure_references"] = later.get("representative_failures", [])
            texts += [f'The error was {item["residual"]:+.9f}, with absolute error {item["absolute_error"]:.9f}. '
                      "The critic flagged polarity, volume and special-residue context via K04 and K07 before measurement. "
                      "Those risk flags left the ranking unchanged under the locked policy.", "",
                      "The Stage 6 Ridge uses reference-position one-hot additive effects without explicit background interaction terms. "
                      "The proline replacement is a plausible context-dependent risk. The assay result provides no evidence for a specific structural mechanism.", "",
                      f'Round 3 received the case in recent feedback ({case["round3_available"]}) and retained the parent search. '
                      f'An accepted hypothesis directly cited this case ({case["round3_directly_cited"]}).', ""]
        case_info.append(case)
    method = "knowledge_agent"
    h2, h3 = (hyp_lookup[method, key] for key in ("R2:H3", "R3:H3"))
    later_rows = attributed([r for r in records if r["method"] == method and r["round"] == 3], h3["hypothesis_id"])
    case_info.append({"case": 5, "name": "Feedback-generated hypothesis", "initial_observation": case_info[1]["observations"][0],
                      "round2": h2, "round3": h3, "observations": later_rows})
    texts += ["## Case 5 · Feedback-generated combination hypothesis", "",
              f'Round 1 measured `K156E:Q184L` at {case_info[1]["observations"][0]["experimental_fitness"]:.9f}. '
              f'Round 2 proposed {h2["hypothesis_id"]}, anchored on that observation. {h2["executable_search"]} '
              f'The filter returned {h2["matched_count"]} candidates and selected {h2["selected_count"]}. The trace preserves '
              "competition for a shared Ridge-ranked top 20. Individual scores for the unselected matches are unavailable in the archive. "
              f'[Round 2 trace]({h2["source_log"]})', "",
              f'Round 3 retained the search as {h3["hypothesis_id"]} and measured both selected candidates. '
              f'[Round 3 trace]({h3["source_log"]})', ""]
    for item in later_rows:
        texts += [f'`{item["mutant"]}`, locked rank {item["rank"]}, predicted {item["predicted_fitness"]:.6f}, '
                  f'experimental {item["experimental_fitness"]:.9f}, elite {item["elite_hit"]}.', ""]
    texts += ["The query required both named substitutions. The previously measured parent had left the pool, and the additional "
              "substitutions had no explicit evidence requirement. The measured backgrounds lack factorial or matched experiments "
              "needed to estimate additivity or synergy.", ""]
    method = "llm_agent"
    failed = [hyp_lookup[method, key] for key in ("R1:H1", "R2:H3", "R3:H3")]
    chosen_tokens = failed[0]["strategy_parameters"]["preferred_substitutions"]
    assessments = [{"round": number, "total_union": traces[method, number]["search_summary"]["deduplicated_matches"],
                    "revision_count": traces[method, number]["search_summary"]["search_revisions"],
                    "latest_prior_feedback": traces[method, number].get("recent_experimental_feedback", {}).get("hypothesis_outcomes", [])}
                   for number in range(1, 4)]
    case_info.append({"case": 6, "name": "Zero-match single-mutant combination", "hypotheses": failed, "observations": [],
                      "availability_feedback": assessments,
                      "independent_initial_singles": {token: singles.get(token) for token in chosen_tokens}})
    texts += ["## Case 6 · Unavailable single-mutant combination", "",
              f'{failed[0]["executable_search"]} The four independent initial single observations were '
              + ", ".join(f'`{t}` {singles[t]:.4f}' for t in chosen_tokens) + ".", "",
              "The combination had zero matches in all three rounds even before the total-mutation cap. The full search union "
              "already exceeded budget in each round, so the within-round shortfall signal never fired. Later prompts recorded zero "
              "matches in the previous hypothesis outcomes. The accepted decisions cited lack of experimental measurements and retained "
              "the query. The subsequent constraints and deeper rationale remain observable only through the logged decisions. "
              "Future iterations could return per-hypothesis availability before ranking and request a separately verifiable revision for zero matches.", ""]
    for h in failed:
        texts += [f'{h["hypothesis_id"]} · {h["decision"]}, {h["matched_count"]} matches. '
                  f'{h["decision_reason"]} [Trace]({h["source_log"]})', ""]
    flattened = [{"case": c["case"], "case_name": c["name"], "method": row.get("method"), "round": row.get("round"),
                  "locked_rank": row.get("rank"), "mutant": row.get("mutant"), ID: row.get(ID),
                  "predicted_fitness": row.get("predicted_fitness"), "experimental_fitness": row.get("experimental_fitness"),
                  "residual": row.get("residual"), "absolute_error": row.get("absolute_error"), "elite_hit": row.get("elite_hit"),
                  "hypothesis_ids": row.get("hypothesis_ids", []),
                  "source": row.get("experimental_path") or (source_link(run, row["method"], row["round"], "experimental_feedback.json")
                                                           if row else c["hypotheses"][-1]["source_log"])}
                 for c in case_info for row in (c["observations"] or [{}])]
    save_csv(directory / "case_study_summary.csv", list(flattened[0]), flattened)
    save_json(directory / "case_study_evidence.json", case_info)
    markdown(directory / "case_studies.md", texts)
    return case_info


def captions(output, perf, sites, props):
    site_index = {(r["method"], r["position"]): r for r in sites["prioritized_site_evidence"]}
    standard_163 = site_index["llm_agent", 163]
    knowledge_184 = site_index["knowledge_agent", 184]
    count_by_group = {(r["method"], r["complexity"]): r["n"] for r in perf["mutation_complexity_summary"]}
    chem = {r["method"]: r for r in props["method_property_comparison"] if r["weighting"] == "variant"}
    items = [
        ("Reference and representative mutant sequences",
         "The 238-residue FASTA and five measured representative sequences are aligned at the union of their substituted sites. "
         "Positions are 1-based. Boxes mark changed residues. The complete sequences and alignment are in the sequence folder. "
         "V163A:S175R appears once in the panel and twice in the method-attributed sequence table."),
        ("Comparative optimization performance",
         "Twenty observations per method and round. Cumulative best includes the 3,000-variant initial history. Cumulative elite "
         "counts include only newly observed variants. Guided methods achieved their highest scores in round 1, followed by a plateau."),
        ("Experimental fitness distribution",
         "Boxplots and deterministically jittered points show all 60 observations per method. Horizontal lines use the locked "
         "high, elite and initial-best thresholds. The low knowledge-arm Q184P observation remains visible."),
        ("Mutation frequency and background enrichment",
         "Panel A plots variants carrying a mutation at each of 238 positions, divided by 60 for each method. Panel B displays "
         "supported sites selected by exact-count-adjusted enrichment. Dashes indicate matching expectations from 42,714 "
         "unlabeled pool variants weighted by method mutation counts. Panel C compares mean measured fitness for eight common "
         "exact substitutions, with marker area rising with the number of observations. Multiple backgrounds contribute to a point. "
         f'Adjusted enrichment was {standard_163["adjusted_enrichment"]:.1f}× at Standard site 163 and '
         f'{knowledge_184["adjusted_enrichment"]:.1f}× at Knowledge site 184.'),
        ("Single, double and multiple mutation performance",
         "A single is one substitution, a double is two, and multiple is three or more. Counts are out of 60 per method. "
         "Zero-count groups have no fitness or hit-rate points. Crosses mark groups with fewer than five observations. "
         f'The Knowledge arm chose {count_by_group["knowledge_agent", "Double"]} doubles, versus '
         f'{count_by_group["llm_agent", "Double"]} for Standard. Counts reflect each method\'s selection strategy.'),
        ("Physicochemical profiles",
         "Stage 5 residue data and Biopython BLOSUM62 annotate the same 240 records. Circles give equal weight to variants "
         "after within-variant averaging. Squares give equal weight to substitution events. BLOSUM62 reports substitution "
         "log odds. Relative to Standard, Knowledge had fewer substitutions per variant "
         f'({chem["knowledge_agent"]["mean_mutation_count"]:.2f} versus {chem["llm_agent"]["mean_mutation_count"]:.2f}) and '
         f'lower mean variant-weighted BLOSUM62 ({chem["knowledge_agent"]["mean_blosum62"]:.3f} versus '
         f'{chem["llm_agent"]["mean_blosum62"]:.3f}).'),
        ("Hypothesis and feedback evolution",
         "Three accepted hypotheses per Agent per round. Edges follow the recorded previous hypothesis IDs. Outlined states "
         "have zero measured nominations. Standard retained its main route, and Knowledge introduced a combination based on a "
         "new measured parent. Hypothesis nominations can have overlapping attribution."),
        ("Representative success and failure cases",
         "Seven method-specific measurements cover the four focal variants and two feedback-derived combinations. "
         "Open circles are pre-measurement Ridge predictions and filled diamonds are observed DMS scores. The shared "
         "V163A:S175R discovery appears in both arms. Q184P shows the largest recorded overprediction."),
    ]
    lines = ["# Figure captions", "", "All eight figures are 300 DPI PNGs generated from the saved Stage 6 experiment and the allowed reference inputs.", ""]
    for index, (name, text) in enumerate(items, start=1):
        lines += [f"## Figure {index} · {name}", "", text, "", f"[Figure {index}](figures/{FIGURE_FILES[index-1]})", ""]
    markdown(output / "figure_captions.md", lines)


def documentation(output, protocol, records, perf, sites, properties, utilization, predictor_summary):
    stats = perf["method_performance_summary"]
    complexity = perf["mutation_complexity_summary"]
    target = sites["prioritized_site_evidence"]
    prop = properties["method_property_comparison"]
    div = properties["sequence_diversity_summary"]
    thresholds = protocol["thresholds"]
    predictor = predictor_summary["test_metrics"]["ridge"]["overall"]
    name = lambda method: DISPLAY[method]
    observed = len(records)
    selected_overlap = next(r for r in perf["pairwise_method_comparison"] if (r["method_a"], r["method_b"]) ==
                            ("model_only", "llm_agent"))
    all_scored = sum(42714 - 20*n for n in range(protocol["rounds"]))
    model_metrics = {row["method"]: row for row in stats}
    decision = ["# Scientific decision analysis", "",
                "The logged Agents demonstrated hypothesis-guided experimental search. They used historical observations to select "
                "sites, substitutions and local parents before Ridge scored candidates. This establishes a decision-making role "
                "for the LLM within the pipeline. The run provides limited evidence about broader scientific reasoning. "
                "Ridge still determined the final ordering within the available hypothesis union.", "",
                f'Model-only scored {all_scored:,} remaining variants across rounds. Its 60 selections overlap the Standard LLM in '
                f'{selected_overlap["overlap"]} variants (Jaccard {selected_overlap["jaccard"]:.3f}).', "",
                "| Arm | Scored across rounds | Elite | API calls | Rejected responses | Tokens | Recorded arm time (s) |",
                "|---|---:|---:|---:|---:|---:|---:|"]
    for method in METHODS[2:]:
        arm = [r for r in utilization if r["method"] == method]
        total = {key: sum(r[key] for r in arm) for key in ("scored", "api_calls", "failed_calls", "tokens", "runtime_seconds")}
        decision += [f'| {name(method)} | {total["scored"]:,} | {model_metrics[method]["elite_count"]} | {total["api_calls"]} | '
                     f'{total["failed_calls"]} | {total["tokens"]:,} | {total["runtime_seconds"]:.1f} |']
    decision += ["", "The Standard arm cited measured successes while retaining its search around sites 146, 38 and 163. "
                 "The Knowledge arm retained its main branches and used a new measured parent to create a combination query. "
                 "Accepted feedback actions were retain or new. The poor Q184P result was available to the next round, "
                 "whose accepted hypotheses retained the parent search without citing that case directly.", "",
                 "The Standard zero-match branch persisted after its lack of hits appeared in feedback. The total search "
                 "union filled the budget each round, so per-hypothesis unavailability never triggered an in-round retry. "
                 "A proposed and matched search with no measured selection remains experimentally unresolved. A measured "
                 "candidate tests one selection in its background and cannot establish a full hypothesis or a causal interaction.", "",
                 "The actual executable query governs candidate membership. Knowledge Round 1 H3 described a requirement for "
                 "two exact replacements, while the locked rule required two target sites and any one preferred exact replacement. "
                 "Its Round 2 combination requested an additional supported change in prose. The executable rule required the "
                 "two named changes and capped total mutations at four. These discrepancies matter when interpreting why a variant matched.", "",
                 "The study uses one seed, one initial split and three rounds. A fixed-predictor or no-feedback ablation is absent. "
                 "Pretraining exposure to public GFP information remains possible. The experiment examines variants from a fixed measured library. "
                 "The adaptive selections provide descriptive comparisons without independent repetitions.", "",
                 "[Hypothesis evolution](hypothesis_evolution_table.csv) · [Utilization and costs](hypothesis_utilization_summary.csv)"]
    markdown(output / "agent_decisions/scientific_decision_analysis.md", decision)
    lines = ["# Stage 7 analysis of virtual GFP evolution", "",
             f"The independent archive audit reconciled {observed} saved observations against the 12 locked lists and Oracle receipts. "
             f'{len({r[ID] for r in records})} distinct sequences were observed across methods. Each method contributed 60 measurements. '
             "The analysis used only already disclosed measurements and unlabeled sequences.", "",
             f'Initial best was `{thresholds["initial_best_variant"]["mutant"]}` at {thresholds["initial_best"]!r}. '
             f'High and elite cutoffs were {thresholds["high"]!r} and {thresholds["elite"]!r}, respectively. The FASTA reference has no fitness value.', "",
             f'The existing Stage 3 held-out summary for the locked Ridge reports Spearman {predictor["spearman"]:.4f}, '
             f'Pearson {predictor["pearson"]:.4f}, and RMSE {predictor["rmse"]:.4f} on {predictor["sample_count"]:,} rows. '
             "Stage 7 imports these aggregate values for report context. The original model selection and test evaluation remain fixed.", "",
             "## Four-method comparison", "",
             "| Method | New mean | New maximum | Cumulative best | High hits | Elite hits | Above initial |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for r in stats:
        lines.append(f'| {name(r["method"])} | {r["mean"]:.4f} | {r["max"]:.4f} | {r["best_observed"]:.4f} | '
                     f'{r["high_count"]}/{r["n"]} | {r["elite_count"]}/{r["n"]} | {r["exceeding_initial_best"]} |')
    lines += ["", "All four methods reached their cumulative-best plateau by round 1, with the Random arm retaining the initial best. "
              "The Standard Agent had the highest new mean and elite count. Knowledge found two variants above the initial best "
              "and had lower average and elite discovery than Standard. The results retain all failed predictions.", "",
              "## Mutation sites and complexity", "",
              "Frequencies count each variant once per site. Substitution-event frequencies divide by all replacements within a group. "
              "Adjusted enrichment divides the observed frequency by the background expectation weighted by the method's exact "
              "mutation-count distribution. Backgrounds with fewer than 20 supporting variants are flagged. Report highlights "
              "require at least three recommendations and an adjusted ratio above one.", "",
              "| Method | Most frequent sites (count / 60) | Leading supported adjusted sites (fold) | Single / double / multiple |",
              "|---|---|---|---:|"]
    for method in METHODS:
        subset = [r for r in target if r["method"] == method]
        common = sorted((r for r in subset if r["among_top_frequency"]), key=lambda r: (-r["variant_count"], r["position"]))
        enriched = sorted((r for r in subset if r["among_supported_adjusted_enrichment"]),
                          key=lambda r: (-r["adjusted_enrichment"], r["position"]))
        n = " / ".join(str(r["n"]) for r in complexity if r["method"] == method)
        lines.append(f'| {name(method)} | ' + ", ".join(f'{r["position"]} ({r["variant_count"]})' for r in common[:3])
                     + " | " + ", ".join(f'{r["position"]} ({r["adjusted_enrichment"]:.1f}×)' for r in enriched[:3])
                     + f" | {n} |")
    lines += ["", "Targeted sites, supported enrichment and independently measured replacements are recorded separately. "
              "The matched initial contrasts control exact mutation count and remain observational. Reported site means describe "
              "whole sequences, and grouped complexity comparisons contain sparse strata and selection bias. An isolated site mechanism "
              "or a causal advantage of mutation complexity is outside these measurements.", "",
              "## Knowledge, chemistry and diversity", "",
              "| Method | Mean count | Variant-weighted BLOSUM62 | Event-weighted BLOSUM62 | Event polarity change | Mean Hamming distance |",
              "|---|---:|---:|---:|---:|---:|"]
    for method in METHODS:
        var, event = [r for r in prop if r["method"] == method]
        distance = next(r for r in div if r["method"] == method and r["scope"] == "all")
        lines.append(f'| {name(method)} | {var["mean_mutation_count"]:.2f} | {var["mean_blosum62"]:.3f} | {event["mean_blosum62"]:.3f} | '
                     f'{event["polarity_change_fraction"]:.1%} | {distance["mean_pairwise_hamming"]:.3f} |')
    lines += ["", "The Knowledge arm examined a narrower region of the candidate library and introduced a distinct high-scoring "
              "local branch. Separate equal-variant and equal-event summaries show how mutational burden changes the weighting. "
              "Neither BLOSUM62 nor polarity changes establish GFP functional effects. [Elite and non-elite property comparison](tables/elite_property_comparison.csv)", "",
              "## Follow-up experiments and improvements", "",
              "- Return per-hypothesis candidate availability even when the union fills the experimental budget. Require a revised "
              "query or a recorded decision to pause each unavailable branch.",
              "- Test budget allocation per hypothesis and uncertainty-aware ranking. Reserve evaluations for informative failures "
              "and independent background combinations with predeclared criteria.",
              "- Add structure or conservation only with documented provenance and check it against individual substitutions and matched observations.",
              "- Use several independently seeded paired runs, a fixed-predictor baseline, and a no-feedback ablation. Report repeats at the run level.",
              "- A laboratory adapter could replace Oracle receipts with variant IDs, barcodes, QC state, assay metadata and measured values. "
              "Keep recommendation hashes and asynchronous result reconciliation at the interface.", "",
              "## Artifact index", "",
              "- [Round summaries and complete Top-20 tables](tables/top20/round_recommendation_summary.md)",
              "- [Representative sequence alignment](sequences/representative_sequence_alignment.txt)",
              "- [Prioritized site and substitution evidence](tables/prioritized_site_evidence.csv) · [Exact replacement evidence](tables/prioritized_substitution_evidence.csv)",
              "- [Complete case studies](case_studies/case_studies.md) · [Scientific decision analysis](agent_decisions/scientific_decision_analysis.md)",
              "- [Figure captions](figure_captions.md) · [Assessment checklist](assessment_requirements_checklist.md) · [References and tool disclosure](reference_sources.md)"]
    markdown(output / "stage7_analysis.md", lines)
    markdown(output / "assessment_requirements_checklist.md", [
        "# Original assessment checklist", "",
        "The supplied assessment document was consulted as a reference. Stage 7 delivers analysis of the saved formal run and report materials.", "",
        "| Assessment requirement | Stage 7 evidence | Status |", "|---|---|---|",
        "| §2(6)a Show Top-k in every round | [12 locked Top-20 tables](tables/top20/round_recommendation_summary.md) | Complete |",
        "| §2(6)b Analyze key-site concentration | [238 positions](tables/position_frequency_all_methods.csv), [adjusted enrichment](tables/mutation_count_adjusted_enrichment.csv), [prioritized site evidence](tables/prioritized_site_evidence.csv) | Complete as a descriptive analysis |",
        "| §2(6)c Compare four methods | [Method summary](tables/method_performance_summary.csv), [pairwise comparison](tables/pairwise_method_comparison.csv) | Complete |",
        "| §2(6)d Analyze successes and failures | [Six cases](case_studies/case_studies.md) | Complete |",
        "| §2(6)e Scientist-like reasoning versus model use | [Decision analysis](agent_decisions/scientific_decision_analysis.md) | Complete |",
        "| §3 Results presentation | [Reference and mutant sequences](sequences/representative_sequences.fasta), [fitness curves and captions](figure_captions.md), [decision log table](agent_decisions/hypothesis_evolution_table.csv) | Complete |",
        "| §5 Single, double and multiple mutation bonus | [Complexity and fitness](tables/mutation_complexity_summary.csv) | Complete |",
        "| §3 Source and AI-use disclosure | [Reference and tool disclosure](reference_sources.md) | Prepared for PDF |",
        "| §3 Small-scale reproducibility | The current synthetic, four-arm, three-round experiment runs via `python -m unittest discover -s tests -p test_evolution.py -v`. Stage 8 should provide a dedicated CLI demo with synthetic inputs and a separate output directory. | Test entry point available |",
        "| §3 Final PDF | The 3–5 page document covering background, dataset, predictor, Agent, knowledge, results, failures and future directions remains a Stage 8 deliverable. | Pending |",
    ])
    versions = ", ".join(f"{key} {value}" for key, value in protocol["software_versions"].items())
    markdown(output / "reference_sources.md", [
        "# Sources and software disclosure for the final report", "",
        "- ProteinGym v1.3 DMS substitutions and metadata supply the benchmark, the reference sequence and the cutoff. "
        "[ProteinGym downloads](https://proteingym.org/download) · [ProteinGym code and dataset index](https://github.com/OATML-Markslab/ProteinGym)",
        "- Sarkisyan et al. (2016), *Local fitness landscape of the green fluorescent protein*. GFP fluorescence DMS is "
        "the source measurement reused as virtual feedback. [Original publication](https://doi.org/10.1038/nature17995)",
        "- Scikit-learn implements Stage 3 Ridge and Random Forest. Ridge was locked for evolutionary selection. "
        "[Ridge](https://scikit-learn.org/1.5/modules/generated/sklearn.linear_model.Ridge.html) · "
        "[RandomForestRegressor](https://scikit-learn.org/1.5/modules/generated/sklearn.ensemble.RandomForestRegressor.html)",
        "- DeepSeek Flash supplied structured hypotheses and critic reviews for the recorded Stage 6 run. The Python workflow "
        "validated JSON and scoped supplied evidence. Stage 7 used the saved traces. [DeepSeek JSON output](https://api-docs.deepseek.com/guides/json_mode/)",
        "- Kyte–Doolittle hydropathy and Grantham side-chain properties supply deterministic annotation scales. "
        "[Kyte–Doolittle](https://web.expasy.org/protscale/pscale/Hydropath.Doolittle.html) · "
        "[Grantham paper](https://doi.org/10.1126/science.185.4154.862) · [Table 1 data](https://maialab.org/grantham/reference/amino_acids_properties.html)",
        "- Henikoff and Henikoff (1992) provide the BLOSUM62 substitution matrix used via Biopython. "
        "[Original publication](https://pmc.ncbi.nlm.nih.gov/articles/PMC50453/) · [Biopython](https://biopython.org/)",
        f"- Formal run package versions recorded in the experiment protocol are {versions}. The pinned project environment also uses python-dotenv.",
        "- OpenAI Codex assisted with writing, running and testing repository code, checking measurements, creating figures "
        "and drafting the report materials in the ChatGPT/Codex conversation. The formal Agent used DeepSeek. "
        "[OpenAI Codex](https://openai.com/codex/)",
        "- Assessment source is the user-supplied Word document 《面向蛋白质定向进化的科学智能体》. See section 二, "
        "item 6 and sections 三 and 五. The local attachment was used to verify scope.",
    ])
