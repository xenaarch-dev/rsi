"""Validation gate: deterministic val pass@1, paired sign test. No LLM judge anywhere."""
from math import comb


def sign_test_p(wins, losses):
    """One-sided P(X >= wins) under H0: each discordant task is a coin flip."""
    n = wins + losses
    if n == 0:
        return 1.0
    return sum(comb(n, i) for i in range(wins, n + 1)) / 2 ** n


def decide(parent_res, cand_res, cfg):
    ids = sorted(set(parent_res) & set(cand_res))
    wins = sum(cand_res[i] and not parent_res[i] for i in ids)
    losses = sum(parent_res[i] and not cand_res[i] for i in ids)
    pa = sum(parent_res[i] for i in ids) / len(ids)
    ca = sum(cand_res[i] for i in ids) / len(ids)
    p = sign_test_p(wins, losses)
    delta = ca - pa
    promote = delta >= cfg["min_delta"] and p <= cfg["alpha"]
    reason = (f"val {pa:.3f} -> {ca:.3f} (delta {delta:+.3f}), wins {wins} / losses {losses}, "
              f"sign-test p={p:.3f}; need delta>={cfg['min_delta']} and p<={cfg['alpha']}")
    return {"promote": promote, "delta": round(delta, 4), "p_value": round(p, 4),
            "wins": wins, "losses": losses, "parent_acc": round(pa, 4), "cand_acc": round(ca, 4),
            "reason": reason}
