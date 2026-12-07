"""Matchup association rules: (phase, batter role, bowler role) -> ball outcome (AR1-AR4).

Use case: a captain or analyst asks "in the death overs, when this type of batter
faces this type of bowler, what tends to happen?" A rule such as
    {phase=death, bat_role=Lower-order Finisher, bowl_role=Strike Pacer} -> {outcome=wicket}
with lift 1.4 says wickets are 40% more likely in that context than on an average ball.

Experiments:
  AR1  Apriori at min_support 0.003 (kept)
  AR2  FP-Growth at the same settings: must find exactly the same itemsets
  AR3  support sweep 0.001 / 0.003 / 0.01 / 0.03
  AR4  the same mining on named players instead of roles: shows why roles are needed

Why Apriori is kept, not FP-Growth (the textbook favourite): on this data Apriori
takes ~0.1 s and mlxtend's FP-Growth ~65 s. FP-Growth wins when there are many items
and long baskets, because Apriori then generates and counts a huge number of
candidates. Here there are only 19 items and every basket holds exactly 4 (one per
group), so Apriori has few candidates and counts each with one vectorised NumPy
operation, while mlxtend's FP-Growth builds its tree in pure Python, one ball at a
time over ~81k balls. FP-Growth still runs once per training as a cross-check.

Only rules of the form context -> outcome are kept; {outcome=dot} -> {phase=powerplay}
is true but useless to a captain. Rules describe co-occurrence, not cause.

Run it:  python -m cricket.models.train_association
"""

import time

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth

from cricket.evaluation.tracking import log_experiment
from cricket.features.matchups import (
    UNCLASSIFIED,
    build_transactions,
    head_to_head,
    player_transactions,
    to_onehot,
)
from cricket.logging_utils import get_logger

log = get_logger(__name__)

MIN_SUPPORT = 0.003      # ~230 balls: enough evidence for a rate to mean something
MIN_LIFT = 1.05          # at least 5% more likely than on an average ball
MAX_LEN = 4              # phase + bat role + bowl role + outcome
SUPPORT_SWEEP = [0.001, 0.003, 0.01, 0.03]
RULE_COLUMNS = ["antecedents", "consequents", "support", "confidence", "lift",
                "lift_vs_phase", "leverage", "conviction", "antecedent_support"]


def frequent_itemsets(onehot: pd.DataFrame, min_support: float = MIN_SUPPORT,
                      algo=apriori) -> tuple[pd.DataFrame, float]:
    # Apriori's default mode materialises every candidate at once (balls x candidates x
    # items) and ran out of memory on ~81k balls; low_memory checks them one at a time.
    kw = {"low_memory": True} if algo is apriori else {}
    t0 = time.perf_counter()
    freq = algo(onehot, min_support=min_support, use_colnames=True, max_len=MAX_LEN, **kw)
    return freq, time.perf_counter() - t0


def _lift_vs_phase(rules: pd.DataFrame, freq: pd.DataFrame) -> pd.Series:
    """Confidence divided by P(outcome | same phase): what the roles add beyond the phase.

    Standard lift compares against the overall rate, so any death-overs rule inherits
    the death overs' high six and wicket rates ({phase=death} -> six alone has lift
    ~1.6). For rules without a phase item this equals the standard lift.
    """
    support = dict(zip(freq.itemsets, freq.support, strict=True))

    def one(r) -> float:
        phase = [i for i in r.antecedents if i.startswith("phase=")]
        if not phase:
            return r.lift
        base = support[frozenset(phase) | r.consequents] / support[frozenset(phase)]
        return r.confidence / base

    return rules.apply(one, axis=1)


def rules_from_itemsets(freq: pd.DataFrame, n_transactions: int,
                        min_lift: float = MIN_LIFT, keep_unclassified: bool = False
                        ) -> pd.DataFrame:
    """Context -> outcome rules with lift >= min_lift, strongest first.

    Rules about "Unclassified" players (under the 120-ball threshold, mostly tail-enders
    and newcomers) are dropped by default: that is a sample-size bucket, not a role.
    Their balls stay in the data, so every support is still a share of all balls.
    """
    if freq.empty:
        return pd.DataFrame(columns=RULE_COLUMNS)
    rules = association_rules(freq, num_itemsets=n_transactions, metric="lift",
                              min_threshold=min_lift)
    only_outcome = rules.consequents.apply(lambda s: all(i.startswith("outcome=") for i in s))
    no_outcome_lhs = ~rules.antecedents.apply(lambda s: any(i.startswith("outcome=") for i in s))
    rules = rules[only_outcome & no_outcome_lhs]
    if not keep_unclassified:
        rules = rules[~rules.antecedents.apply(
            lambda s: any(i.endswith(f"={UNCLASSIFIED}") for i in s))]
    rules = rules.assign(lift_vs_phase=_lift_vs_phase(rules, freq)).sort_values(
        ["lift", "support"], ascending=False)
    rules["antecedents"] = rules.antecedents.apply(sorted)   # frozenset -> list (serialisable)
    rules["consequents"] = rules.consequents.apply(sorted)
    rules = rules.rename(columns={"antecedent support": "antecedent_support"})
    return rules[RULE_COLUMNS].reset_index(drop=True)


def mine_rules(onehot: pd.DataFrame, min_support: float = MIN_SUPPORT,
               min_lift: float = MIN_LIFT, algo=apriori, keep_unclassified: bool = False):
    freq, elapsed = frequent_itemsets(onehot, min_support, algo)
    return rules_from_itemsets(freq, len(onehot), min_lift, keep_unclassified), freq, elapsed


def same_itemsets(a: pd.DataFrame, b: pd.DataFrame, tol: float = 1e-12) -> bool:
    """True when two frequent-itemset tables hold the same itemsets with the same support."""
    sa = dict(zip(a.itemsets, a.support, strict=True))
    sb = dict(zip(b.itemsets, b.support, strict=True))
    return sa.keys() == sb.keys() and all(abs(sa[k] - sb[k]) <= tol for k in sa)


def support_sweep(onehot: pd.DataFrame, supports=SUPPORT_SWEEP) -> pd.DataFrame:
    rows = []
    for s in supports:
        rules, freq, sec = mine_rules(onehot, min_support=s)
        rows.append({"min_support": s, "itemsets": len(freq), "rules": len(rules),
                     "median_lift": float(rules.lift.median()) if len(rules) else float("nan"),
                     "seconds": sec})
    return pd.DataFrame(rows)


def player_level(deliveries: pd.DataFrame, min_support: float = MIN_SUPPORT) -> dict:
    """AR4: mine named batter/bowler baskets. A rule about a *pair* needs both a
    batter= and a bowler= item in its antecedent."""
    t = player_transactions(deliveries)
    rules, freq, sec = mine_rules(to_onehot(t), min_support=min_support)
    def names_a_pair(items) -> bool:
        return (any(i.startswith("batter=") for i in items)
                and any(i.startswith("bowler=") for i in items))

    is_pair = rules.antecedents.apply(names_a_pair)
    pair_balls = t.groupby(["batter", "bowler"]).size()
    return {"itemsets": len(freq), "rules": len(rules), "pair_rules": int(is_pair.sum()),
            "max_pair_balls": int(pair_balls.max()),
            "median_pair_balls": float(pair_balls.median()),
            "pairs_at_min_support": int((pair_balls >= min_support * len(t)).sum()),
            "seconds": sec}


def train_association(deliveries: pd.DataFrame, roles: pd.DataFrame,
                      compare_fpgrowth: bool = True) -> dict:
    """Mine role-level matchup rules and run AR1-AR4.

    compare_fpgrowth=False skips the ~1-minute FP-Growth cross-check (AR2); the
    tests use it and check the two algorithms agree on a sample instead.
    """
    transactions = build_transactions(deliveries, roles)
    onehot = to_onehot(transactions)
    n = len(onehot)
    params = {"min_support": MIN_SUPPORT, "min_lift": MIN_LIFT, "max_len": MAX_LEN}

    freq, t_ap = frequent_itemsets(onehot, algo=apriori)                  # AR1 (kept)
    rules = rules_from_itemsets(freq, n)
    log_experiment("association", "AR1_apriori", params,
                   {"itemsets": len(freq), "rules": len(rules), "seconds": t_ap,
                    "top_lift": float(rules.lift.max()) if len(rules) else 0.0})
    t_fp, same = float("nan"), float("nan")
    if compare_fpgrowth:                                                   # AR2 (check)
        freq_fp, t_fp = frequent_itemsets(onehot, algo=fpgrowth)
        same = float(same_itemsets(freq, freq_fp))
        log_experiment("association", "AR2_fpgrowth", params,
                       {"itemsets": len(freq_fp), "seconds": t_fp,
                        "same_itemsets_as_apriori": same})

    sweep = support_sweep(onehot)
    for r in sweep.itertuples():
        log_experiment("association", f"AR3_support_{r.min_support}",
                       {"min_support": r.min_support},
                       {"itemsets": r.itemsets, "rules": r.rules, "seconds": r.seconds})

    players = player_level(deliveries)
    log_experiment("association", "AR4_player_level", params, players)

    log.info("association: %d balls, %d itemsets, %d rules (apriori %.2fs, fpgrowth %.2fs, "
             "same itemsets: %s); player level: %d pair rules", n, len(freq), len(rules),
             t_ap, t_fp, same, players["pair_rules"])
    return {
        "task": "association",
        "model": None,
        "model_name": "apriori",
        "rules": rules,
        "head_to_head": head_to_head(deliveries),
        "base_rates": transactions.outcome.value_counts(normalize=True),
        "metrics": {"n_rules": len(rules), "apriori_sec": t_ap, "fpgrowth_sec": t_fp,
                    "top_lift": float(rules.lift.max()) if len(rules) else 0.0,
                    "same_itemsets": same},
        "primary_metric": None,
        "support_sweep": sweep,
        "player_level": players,
        "transactions": transactions,   # for the oracle test and the notebook (not saved)
    }


def filter_rules(rules: pd.DataFrame, phase: str | None = None, bat_role: str | None = None,
                 bowl_role: str | None = None, outcome: str | None = None,
                 limit: int | None = 10, sort_by: str = "lift") -> pd.DataFrame:
    """Rules whose context contains every given item (the API's /matchups/rules query).

    sort_by="lift_vs_phase" ranks by what the roles add beyond the phase."""
    keep = pd.Series(True, index=rules.index)
    for group, value in (("phase", phase), ("bat_role", bat_role), ("bowl_role", bowl_role)):
        if value is not None:
            keep &= rules.antecedents.apply(lambda a, it=f"{group}={value}": it in a)
    if outcome is not None:
        keep &= rules.consequents.apply(lambda c, it=f"outcome={outcome}": it in c)
    out = rules[keep].sort_values([sort_by, "support"], ascending=False)
    return out.head(limit) if limit else out


def main() -> None:
    from cricket.config import PROCESSED_DIR
    from cricket.features.common import load_tables
    from cricket.models.train_clustering import train_clustering

    _, deliveries, _ = load_tables()
    roles = train_clustering(deliveries)["roles"]
    result = train_association(deliveries, roles)
    result["rules"].to_parquet(PROCESSED_DIR / "matchup_rules.parquet", index=False)
    result["head_to_head"].to_parquet(PROCESSED_DIR / "head_to_head.parquet", index=False)
    with pd.option_context("display.width", 200, "display.max_colwidth", 90):
        print(result["rules"].head(15).round(3).to_string())
        print(result["metrics"])
        print(result["support_sweep"].round(3).to_string())
        print(result["player_level"])


if __name__ == "__main__":
    main()
