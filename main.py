"""
Lean local superforecaster for Polymarket binary contracts.

What changed vs. the original serial pipeline, and why:
  1. The MARKET PRICE is the prior. The model only earns the right to move off
     it. Beating a money-weighted market is hard, so we shrink toward it.
  2. Estimators are INDEPENDENT (an ensemble), not a chain. No compounding
     hallucination, no anchoring on a previous phase's invented numbers. They
     are also market-blind, so they're a real signal instead of the model
     parroting the price back at you.
  3. Everything is SCORED. The backtest compares the model's Brier score
     against simply trusting the market, so you can tell if any of this helps.

Requires: ollama (with llama3.1 / llama3.2 pulled), duckduckgo_search, requests.
"""

import json
import math
import re
import statistics
import requests

try:
    import ollama
except ImportError:
    ollama = None

try:
    from duckduckgo_search import DDGS
except ImportError:
    DDGS = None


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
ROUTER_MODEL = "llama3.2"   # fast, for domain classification
MAIN_MODEL = "llama3.2"     # the estimators

# 0.0 = fully trust the market, 1.0 = fully trust the model.
# START LOW. Only raise it after your backtest shows the model's Brier score
# is actually lower than the market's. Trust is earned, not assumed.
PRIOR_TRUST = 0.45

LENSES_RESULT = {
    'Outside View': "",
    'Inside View': "",
    'Decomposition Lens': "",
    'Arguments': "",
    'Judge': ""
}


# --------------------------------------------------------------------------
# Math helpers. Probabilities are combined in log-odds (logit) space, which is
# the correct space for blending / averaging probabilities.
# --------------------------------------------------------------------------
def clamp(p, lo=0.01, hi=0.99):
    return max(lo, min(hi, p))

def logit(p):
    p = clamp(p)
    return math.log(p / (1 - p))

def sigmoid(x):
    return 1 / (1 + math.exp(-x))

def brier(prob, outcome):
    """outcome is 1 (YES happened) or 0 (it didn't). Lower is better."""
    return (prob - outcome) ** 2


# --------------------------------------------------------------------------
# Polymarket data
# --------------------------------------------------------------------------
def fetch_polymarket_event(market_url):
    """
    Fetch an event and return its binary contracts. Each contract is a single
    YES/NO question with its current market probability. A multi-candidate
    event (e.g. '2026 NBA Champion') contains many such contracts.
    """
    match = re.search(r"polymarket\.com/event/([^/?]+)", market_url)
    if not match:
        raise ValueError("URL must look like https://polymarket.com/event/<slug>")
    slug = match.group(1)

    resp = requests.get(f"https://gamma-api.polymarket.com/events?slug={slug}", timeout=10)
    resp.raise_for_status()
    events = resp.json()
    if not events:
        raise ValueError(f"No event found for slug '{slug}'")

    event = events[0]
    contracts = []
    for m in event.get("markets", []):
        prices = m.get("outcomePrices")
        # Gamma serves this as a JSON-ENCODED STRING, e.g. '["0.25","0.75"]'.
        # This is the bug that made your old version always report "Unknown".
        if isinstance(prices, str):
            try:
                prices = json.loads(prices)
            except json.JSONDecodeError:
                prices = None
        if not prices:
            continue
        try:
            yes_prob = float(prices[0])
        except (ValueError, TypeError, IndexError):
            continue
        contracts.append({
            "question": m.get("question") or event.get("title", "Untitled"),
            "market_prob": yes_prob,
            "resolution_criteria": m.get("resolutionCriteria") or event.get("description", ""),
        })

    contracts.sort(key=lambda c: c["market_prob"], reverse=True)
    return {"title": event.get("title", "Untitled"), "url": market_url, "contracts": contracts}


# --------------------------------------------------------------------------
# Lightweight research: one shared web pass per question (not per estimator).
# --------------------------------------------------------------------------
def research(query, max_results=4):
    if DDGS is None:
        return "(web search unavailable)"
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
    except Exception as e:
        return f"(search failed: {e})"
    if not results:
        return "(no results found)"
    return "\n\n".join(f"- {r.get('body', '')}" for r in results)


# --------------------------------------------------------------------------
# Domain router. Right now it only swaps a hint; to truly specialise, give each
# domain its OWN data source (a sports-stats API, on-chain data, polling, ...).
# --------------------------------------------------------------------------
DOMAIN_HINTS = {
    "POLITICS": "Weigh polling, demographics, incumbency, and historical base rates.",
    "FINANCE":  "Weigh macro indicators, rate paths, and analyst consensus.",
    "SPORTS":   "Weigh team/athlete form, injuries, schedule, and head-to-head base rates.",
    "CRYPTO":   "Weigh on-chain activity, liquidity, and protocol/developer momentum.",
    "GENERAL":  "Weigh base rates, verifiable data, and strong causal signals.",
}

def classify_domain(title, criteria):
    if ollama is None:
        return "GENERAL"
    prompt = (
        "Classify this prediction market into ONE of: "
        "POLITICS, FINANCE, SPORTS, CRYPTO, GENERAL.\n"
        f"Title: {title}\nDetails: {criteria}\n"
        "Answer with ONLY the single category word."
    )
    try:
        out = ollama.generate(
            model=ROUTER_MODEL, prompt=prompt, options={"temperature": 0.2}
        )["response"].strip().upper()
        return out if out in DOMAIN_HINTS else "GENERAL"
    except Exception:
        return "GENERAL"


# --------------------------------------------------------------------------
# The ensemble. Each lens is an INDEPENDENT estimate from a different angle.
# None of them sees the market price, and none sees the others' answers.
# --------------------------------------------------------------------------
LENSES = [
    ("OUTSIDE VIEW",
     "Ignore the hype around this specific case. What is the BASE RATE for this "
     "kind of event across many similar past situations? Anchor on that frequency."),

    ("INSIDE VIEW",
     "Look at the specifics of THIS case and the recent developments. What about "
     "this particular situation pushes the odds above or below the base rate?"),

    ("DECOMPOSION LENSE",
        "Break this into the independent things that must ALL be true"
        "for YES. Estimate each sub-probability, then multiply them. If several uncertain"
        "things must all line up, the real probability is lower than it first appears.."
    )
]

def _parse_prob(content): ## Pull a probability out of the model's output, which should be JSON but might not be.
    """Robustly pull a probability in [0,1] out of (ideally JSON) model output."""
    p = None
    try:
        p = float(json.loads(content).get("probability"))
        print(content)
    except (json.JSONDecodeError, TypeError, ValueError, AttributeError):
        m = re.search(r"(\d{1,3}(?:\.\d+)?)", content or "")
        if m:
            p = float(m.group(1))
    if p is None:
        return None
    if p > 1:            # model answered as a percentage
        p /= 100.0
    return clamp(p)

def _ask_probability(domain_hint, lens_instruction, contract, research_text): ## We ask the prob of an event happening, not the prob of the bear case. The lens instruction should guide the model's reasoning, but the final question is always "What's the probability this resolves YES?"
    system = (
        "You are a careful, well-calibrated forecaster. You think in probabilities, "
        "express uncertainty honestly, and avoid overconfidence. "
        f"{domain_hint} "
        f"Reasoning lens for this estimate: {lens_instruction} "
        'Respond ONLY with JSON: {"probability": <number 0-100>, "reason": "<one sentence>"}.'
    )
    user = (
        f"Question (resolves YES/NO): {contract['question']}\n"
        f"Resolution criteria: {contract['resolution_criteria'][:600]}\n\n"
        f"Recent web findings:\n{research_text[:1500]}\n\n"
        "Give your probability that this resolves YES."
    )
    resp = ollama.chat(
        model=MAIN_MODEL,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}],
        format="json",                      # force JSON out of the local model
        options={"temperature": 0},
    )

    return _parse_prob(resp["message"]["content"])

def judge_argument(argument_text, contract, domain_hint, estimates):

    system = (
        "You are a careful, well-calibrated forecaster. You weigh evidence honestly "
        "and avoid overconfidence. " f"{domain_hint} "
        "You are given a BULL argument (for YES) and a BEAR argument (for NO), plus "
        "independent estimates. Decide which side is stronger and whether the "
        "estimates support or undercut each side. Then output your single best "
        "probability that the market resolves YES. "
        'Respond ONLY with JSON: {"probability": <number 0-100>, "reason": "<one sentence>"}.'
    )
    user = (
        f"Question (resolves YES/NO): {contract['question']}\n"
        f"Resolution criteria: {contract['resolution_criteria'][:600]}\n\n"
        f"Argument to evaluate:\n{argument_text[:1500]}\n\n"
        f"Independent estimates from the lenses:\n" + "\n".join(f"- {name}: {p * 100:.1f}%" for name, p in estimates) + "\n\n"
        "Evaluate this argument."
    )
    resp = ollama.chat(
        model=MAIN_MODEL,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}],
        format="json",
        options={"temperature": 0.2},
    )
    return _parse_prob(resp["message"]["content"])



def forecast_contract(contract, domain_hint, research_text, trust=PRIOR_TRUST, verbose=True):
    # 1. honest estimators (market-blind)
    estimates = []
    for name, instruction in LENSES:
        try:
            p = _ask_probability(domain_hint, instruction, contract, research_text)
            LENSES_RESULT[name] = p
        
        except Exception as e:
            p = None
            if verbose: print(f"   [{name}] failed: {e}")
        if p is not None:
            estimates.append((name, p))
            if verbose: print(f"   [{name:12}] -> {p*100:5.1f}%")

    market_prob = contract["market_prob"]

    # 2. bull + bear ARGUMENTS (text, not votes)
    try:
        arguments = create_argument(contract, domain_hint, research_text)
        LENSES_RESULT['Arguments'] = arguments
        
    except Exception:
        arguments = ""

    # 3. judge -> ONE market-blind P(YES). Fall back to lens median, then market.
    judge_prob = None
    if estimates:
        try:
            judge_prob = judge_argument(arguments, contract, domain_hint, estimates)
            LENSES_RESULT['Judge'] = judge_prob
        except Exception as e:
            if verbose: print(f"   [JUDGE] failed: {e}")

    if judge_prob is not None:
        model_prob = judge_prob
    elif estimates:
        model_prob = sigmoid(statistics.median([logit(p) for _, p in estimates]))
    else:
        return {"model_prob": None, "market_prob": market_prob,
                "final_prob": market_prob, "edge": 0.0, "estimates": []}

    # 4. blend with the market PRIOR (this step was lost)
    final_prob = sigmoid(trust * logit(model_prob) + (1 - trust) * logit(market_prob))
    return {"model_prob": model_prob, "market_prob": market_prob,
            "final_prob": final_prob, "edge": final_prob - market_prob,
            "estimates": estimates}


def create_argument(contract, domain_hint, research_text):
    system = (
        "You are a careful, well-calibrated forecaster. You think in probabilities, "
        "express uncertainty honestly, and avoid overconfidence. "
        f"{domain_hint} "
        "Given the question, resolution criteria, and recent research findings, "
        "construct a BULL argument for why this market resolves YES, and a BEAR argument for why it resolves NO. "
        "Weigh the factors that push the probability up or down."
    )
    user = (
        f"Question (resolves YES/NO): {contract['question']}\n"
        f"Resolution criteria: {contract['resolution_criteria'][:600]}\n\n"
        f"Recent web findings:\n{research_text[:1500]}\n\n"
        "Construct your argument."
    )
    resp = ollama.chat(
        model=MAIN_MODEL,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}],
        options={"temperature": 0.5},
    )
    return resp["message"]["content"]



# --------------------------------------------------------------------------
# Live forecast
# --------------------------------------------------------------------------
def run_live(market_url, top_n=1):
    event = fetch_polymarket_event(market_url)
    print(f"\nEvent: {event['title']}  ({len(event['contracts'])} contracts)")

    for contract in event["contracts"][:top_n]:
        domain = classify_domain(contract["question"], contract["resolution_criteria"])
        print(f"\n--- {contract['question']}")
        print(f"    domain={domain}  market={contract['market_prob'] * 100:.1f}%")
        rtext = research(contract["question"])
        result = forecast_contract(contract, DOMAIN_HINTS[domain], rtext)

        print(f"\n    MARKET : {result['market_prob'] * 100:5.1f}%")
        if result["model_prob"] is not None:
            print(f"    MODEL  : {result['model_prob'] * 100:5.1f}%  (ensemble, market-blind)")
        print(f"    FINAL  : {result['final_prob'] * 100:5.1f}%  (blended with market prior)")
        direction = "YES underpriced" if result["edge"] > 0 else "YES overpriced"
        print(f"    EDGE   : {result['edge'] * 100:+5.1f} pts  ({direction})")


def resume_forecasts(reasoning):
    """" 
    Resume all the resoning and the forecasting points of view made by the agents.
    Creates a pdf well-detailed with all the reasoning and the final forecast of each agent.
    
    """

    reasoning = json.dumps(LENSES_RESULT)

    response = ollama.chat(
        model=MAIN_MODEL,
        messages=[{"role": "system", "content": "You are a careful, well-educated Harvard professor, and you are asked to resume all the reasoning and the forecasting points of view made by the agents. You will create a pdf well-detailed with all the reasoning and the final forecast of each agent, allowing everybody to understand all the point of view, soft spots, and the final forecast of each agent."},
                  {"role": "user", "content": reasoning}],
        options={"temperature": 0.5},
    )
    return response["message"]["content"]

def compute_error_dispersion(items):
    """Measure how much the model's errors vary across contracts. Higher is more
    confidence-worthy, because it means the model is actually learning something
    about which questions are easy or hard, instead of just parroting the same
    probability for everything."""
    errors = [abs(it["final_prob"] - it["outcome"]) for it in items if it["final_prob"] is not None]
    return statistics.stdev(errors) if len(errors) > 1 else 0.0

# --------------------------------------------------------------------------
# Backtest: the only thing that tells you whether any of this works.
# --------------------------------------------------------------------------
def backtest(items, trust=PRIOR_TRUST, use_research=False): ## Actually iundestrand how the model performs in comparison to the market. 
                                                            ## Thanks to this I can actually understand what the TRUST_VALUE should be. If the model's Brier score is much better than the market's, I can raise the trust and let it move the price more. If it's worse, I should lower the trust and rely more on the market. The backtest gives me a clear signal on how well the model is doing against the market, which is crucial for setting that trust parameter appropriately.
    """
    items: list of RESOLVED binary markets, each:
        {
          "question": str,
          "resolution_criteria": str,   # optional
          "market_prob": float,         # YES price AT FORECAST TIME (see note!)
          "outcome": 0 or 1,            # did YES actually happen
        }

    Two traps to avoid:
      * 'market_prob' must be the price BEFORE resolution. If you feed the final
        resolved price (~0 or ~1), you're grading the market against itself. Pull
        a snapshot from N days before close via the CLOB /prices-history endpoint.
      * Keep use_research=False here. Searching the web today knows how the event
        turned out -> lookahead bias that will flatter the model.
    """
    model_briers, market_briers, rows = [], [], []
    for it in items:
        contract = {
            "question": it["question"],
            "market_prob": it["market_prob"],
            "resolution_criteria": it.get("resolution_criteria", ""),
        }
        domain = classify_domain(contract["question"], contract["resolution_criteria"])
        rtext = research(contract["question"]) if use_research else "(research disabled for backtest)"
        result = forecast_contract(contract, DOMAIN_HINTS[domain], rtext, trust=trust, verbose=False)

        mb = brier(result["final_prob"], it["outcome"])
        kb = brier(it["market_prob"], it["outcome"])
        model_briers.append(mb)
        market_briers.append(kb)
        rows.append((it["question"][:44], it["market_prob"], result["final_prob"],
                     it["outcome"], mb, kb))

    print("\n%-44s %7s %7s %4s %7s %7s" % ("question", "mkt", "final", "out", "mBrier", "kBrier"))
    for q, mk, fn, out, mb, kb in rows:
        print("%-44s %6.1f%% %6.1f%% %4d %7.3f %7.3f" % (q, mk * 100, fn * 100, out, mb, kb))

    n = max(len(items), 1)
    avg_model = sum(model_briers) / n
    avg_market = sum(market_briers) / n
    print("\n  Model  mean Brier: %.4f" % avg_model)
    print("  Market mean Brier: %.4f" % avg_market)
    print("  -> " + ("MODEL BEATS MARKET (lower is better)" if avg_model < avg_market
                      else "market wins -- don't trust the edge yet"))
    return {"model_brier": avg_model, "market_brier": avg_market}


if __name__ == "__main__":
    # 1) Live forecast on the top contract of an event.
    run_live("https://polymarket.com/event/spacex-ipo-closing-market-cap-above", top_n=1)
    resume = resume_forecasts()
    print("\n\n--- RESUME OF THE FORECASTS ---\n")
    print(resume)

    # 2) Backtest. Fill this with RESOLVED markets and their forecast-time prices.
    resolved = [
        # {"question": "Will X win?",            "market_prob": 0.62, "outcome": 1},
        # {"question": "Will Y happen by date?", "market_prob": 0.30, "outcome": 0},
    ]
    if resolved:
        backtest(resolved)
    else:
        print("\n(Add resolved markets to `resolved` to run the backtest.)")