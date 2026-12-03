import math
from typing import Literal, TypedDict
import numpy as np

# ---------------------------------------------------------------------------
# SKILL LAYER: Synthetic Physics Generator, Control Region, Systematics, Stats
# ---------------------------------------------------------------------------


def generate_physics_world(seed: int = 42, true_mu: float = 1.0, peak_mass: float = 125.0):
    rng = np.random.default_rng(seed)

    # Smooth falling SM diphoton background in [100, 160] GeV
    n_bg_mc = 120_000
    n_bg_data = 12_000
    n_sig_expected = 140.0  # Expected SM signal at mu = 1

    # Inverse transform for exponential falling spectrum: p(m) ~ exp(-(m - 100)/tau), tau = 28 GeV
    tau = 28.0
    u_mc = rng.uniform(0, 1, n_bg_mc)
    m_bg_mc = 100.0 - tau * np.log(1 - u_mc * (1 - math.exp(-60.0 / tau)))

    u_data = rng.uniform(0, 1, n_bg_data)
    m_bg_data = 100.0 - tau * np.log(1 - u_data * (1 - math.exp(-60.0 / tau)))

    # Truth & reco signal (detector mass resolution sigma = 1.6 GeV, 78% reco efficiency)
    n_sig_truth = rng.poisson(n_sig_expected * max(true_mu, 0.0))
    m_sig_truth = rng.normal(peak_mass, 0.4, n_sig_truth)
    keep_mask = rng.uniform(0, 1, n_sig_truth) < 0.78
    m_sig_reco = rng.normal(m_sig_truth[keep_mask], 1.6)
    m_sig_reco = m_sig_reco[(m_sig_reco >= 100.0) & (m_sig_reco <= 160.0)]

    # Control region (inverted photon ID -> pure background proxy with shifted slope)
    n_cr = 8_000
    u_cr = rng.uniform(0, 1, n_cr)
    m_cr_data = 100.0 - 24.0 * np.log(1 - u_cr * (1 - math.exp(-60.0 / 24.0)))
    m_cr_mc = 100.0 - 24.0 * np.log(1 - rng.uniform(0, 1, 40_000) * (1 - math.exp(-60.0 / 24.0)))

    observed_sr = np.concatenate([m_bg_data, m_sig_reco])
    bins = np.linspace(100.0, 160.0, 61)  # 1 GeV bins
    return {
        "bins": bins,
        "observed_sr": observed_sr,
        "bg_mc": m_bg_mc,
        "cr_data": m_cr_data,
        "cr_mc": m_cr_mc,
        "truth_meta": {"true_mu": true_mu, "peak_mass": peak_mass, "n_sig_reco": len(m_sig_reco)},
    }


def fit_background_sidebands(counts: np.ndarray, centers: np.ndarray, peak_mass: float = 125.0, window: float = 5.0):
    """Fit exponential background on sidebands outside |m - peak_mass| <= window."""
    sideband = np.abs(centers - peak_mass) > window
    x = centers[sideband] - 100.0
    y = np.maximum(counts[sideband], 1.0)
    # Linear fit on log(y) = a - b * x
    b_hat, a_hat = np.polyfit(x, np.log(y), 1)
    slope = -b_hat
    pred_all = math.exp(a_hat) * np.exp(-slope * (centers - 100.0))
    # Scale to match sideband integral
    scale = counts[sideband].sum() / pred_all[sideband].sum()
    return pred_all * scale, slope


def compute_discovery_significance(
    obs_counts: np.ndarray,
    bg_counts: np.ndarray,
    centers: np.ndarray,
    peak_mass: float = 125.0,
    sigma_m: float = 1.6,
    sig_norm: float = 140.0,
    syst_rel: float = 0.08,
):
    """Binned profile-like log-likelihood ratio scan over signal strength mu >= 0."""
    weights = np.exp(-0.5 * ((centers - peak_mass) / sigma_m) ** 2)
    weights /= weights.sum()
    s_template = sig_norm * weights

    def neg_two_nll(mu: float, theta: float) -> float:
        # theta models combined normalization/shape nuisance in standard deviations
        b_eff = np.maximum(bg_counts * (1.0 + syst_rel * theta), 1e-3)
        s_eff = np.maximum(mu * s_template * (1.0 + 0.5 * syst_rel * theta), 0.0)
        exp_c = b_eff + s_eff
        poisson_term = 2.0 * np.sum(exp_c - obs_counts + np.where(obs_counts > 0, obs_counts * np.log(np.maximum(obs_counts, 1e-9) / exp_c), 0.0))
        return float(poisson_term + theta**2)

    # Background-only best fit (mu = 0)
    thetas = np.linspace(-3.0, 3.0, 121)
    nll_bg = min(neg_two_nll(0.0, float(th)) for th in thetas)

    # Best fit over mu in [0, 3]
    mus = np.linspace(0.0, 3.0, 61)
    best_mu, best_nll_sb = 0.0, float("inf")
    for mu in mus:
        val = min(neg_two_nll(float(mu), float(th)) for th in thetas)
        if val < best_nll_sb:
            best_nll_sb = val
            best_mu = float(mu)

    q0 = max(0.0, nll_bg - best_nll_sb)
    z_score = math.sqrt(q0)
    return {"z_score": z_score, "mu_hat": best_mu, "q0": q0}


# ---------------------------------------------------------------------------
# HARNESS & LANGGRAPH STATE
# ---------------------------------------------------------------------------


class DiscoveryState(TypedDict):
    blinded: bool
    syst_rel: float
    retry_count: int
    cr_ok: bool
    closure_ok: bool
    z_score: float
    mu_hat: float
    gate_status: str
    verdict: str
    world: dict


def agent_control_region_and_bg(state: DiscoveryState) -> DiscoveryState:
    w = state["world"]
    bins = w["bins"]
    centers = 0.5 * (bins[:-1] + bins[1:])

    cr_obs, _ = np.histogram(w["cr_data"], bins=bins)
    cr_mc, _ = np.histogram(w["cr_mc"], bins=bins)
    cr_mc_scaled = cr_mc * (cr_obs.sum() / max(cr_mc.sum(), 1))
    # Reduced chi2 check in control region
    chi2_red = np.mean(((cr_obs - cr_mc_scaled) ** 2) / np.maximum(cr_mc_scaled, 1.0))

    obs_sr, _ = np.histogram(w["observed_sr"], bins=bins)
    bg_est, _ = fit_background_sidebands(obs_sr, centers, peak_mass=125.0, window=5.0)

    state["cr_ok"] = bool(chi2_red < 1.5)
    state["world"]["obs_sr_counts"] = obs_sr
    state["world"]["bg_est_counts"] = bg_est
    state["world"]["centers"] = centers
    return state


def harness_verification_gates(state: DiscoveryState) -> DiscoveryState:
    """Gate 1: CR agreement. Gate 2: Signal-injection closure check on background MC."""
    w = state["world"]
    bins = w["bins"]
    centers = state["world"]["centers"]

    bg_mc_counts, _ = np.histogram(w["bg_mc"], bins=bins)
    bg_mc_scaled = bg_mc_counts * (w["obs_sr_counts"].sum() / max(bg_mc_counts.sum(), 1))
    # Inject synthetic mu=1 signal into scaled MC to verify pipeline recovers mu ~ 1
    weights = np.exp(-0.5 * ((centers - 125.0) / 1.6) ** 2)
    weights /= weights.sum()
    injected_counts = np.round(bg_mc_scaled + 140.0 * weights).astype(float)
    bg_fit_inj, _ = fit_background_sidebands(injected_counts, centers, peak_mass=125.0, window=5.0)
    closure = compute_discovery_significance(injected_counts, bg_fit_inj, centers, syst_rel=state["syst_rel"])

    closure_ok = 0.7 <= closure["mu_hat"] <= 1.3
    state["closure_ok"] = closure_ok

    if not state["cr_ok"] or not closure_ok:
        state["gate_status"] = "FAIL"
        state["syst_rel"] = min(0.25, state["syst_rel"] + 0.04)
        state["retry_count"] += 1
    else:
        state["gate_status"] = "PASS"
        state["blinded"] = False  # Unblind only after gates pass
    return state


def agent_unblind_and_significance(state: DiscoveryState) -> DiscoveryState:
    res = compute_discovery_significance(
        obs_counts=state["world"]["obs_sr_counts"].astype(float),
        bg_counts=state["world"]["bg_est_counts"],
        centers=state["world"]["centers"],
        syst_rel=state["syst_rel"],
    )
    state["z_score"] = res["z_score"]
    state["mu_hat"] = res["mu_hat"]
    state["verdict"] = "DISCOVERY (Z >= 5.0)" if res["z_score"] >= 5.0 else f"EVIDENCE / LIMIT (Z = {res['z_score']:.2f})"
    return state


def route_after_gates(state: DiscoveryState) -> Literal["unblind", "retry", "abort"]:
    if state["gate_status"] == "PASS":
        return "unblind"
    if state["retry_count"] < 2:
        return "retry"
    return "abort"


def run_discovery_graph(initial_state: DiscoveryState) -> DiscoveryState:
    try:
        from langgraph.graph import END, StateGraph

        graph = StateGraph(DiscoveryState)
        graph.add_node("cr_and_bg", agent_control_region_and_bg)
        graph.add_node("verify_gates", harness_verification_gates)
        graph.add_node("unblind_stats", agent_unblind_and_significance)

        graph.set_entry_point("cr_and_bg")
        graph.add_edge("cr_and_bg", "verify_gates")
        graph.add_conditional_edges(
            "verify_gates",
            route_after_gates,
            {"unblind": "unblind_stats", "retry": "cr_and_bg", "abort": END},
        )
        graph.add_edge("unblind_stats", END)
        app = graph.compile()
        return app.invoke(initial_state)
    except ImportError:
        # Fallback runner if langgraph package is not installed
        s = dict(initial_state)
        while True:
            s = agent_control_region_and_bg(s)
            s = harness_verification_gates(s)
            nxt = route_after_gates(s)
            if nxt == "unblind":
                return agent_unblind_and_significance(s)
            if nxt == "abort":
                s["verdict"] = "ABORTED: Verification gates failed"
                return s


if __name__ == "__main__":
    world = generate_physics_world(seed=125, true_mu=1.0, peak_mass=125.0)
    init_state: DiscoveryState = {
        "blinded": True,
        "syst_rel": 0.06,
        "retry_count": 0,
        "cr_ok": False,
        "closure_ok": False,
        "z_score": 0.0,
        "mu_hat": 0.0,
        "gate_status": "PENDING",
        "verdict": "PENDING",
        "world": world,
    }
    final = run_discovery_graph(init_state)
    print(f"Truth injected mu: {world['truth_meta']['true_mu']:.2f} | Reco signal events: {world['truth_meta']['n_sig_reco']}")
    print(f"Gate status: {final['gate_status']} | Retries: {final['retry_count']} | Final syst: {final['syst_rel']:.2f}")
    print(f"Fitted mu_hat: {final['mu_hat']:.2f} | Significance Z: {final['z_score']:.2f} sigma")
    print(f"Verdict: {final['verdict']}")
