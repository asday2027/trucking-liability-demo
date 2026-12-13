# Job-Level Liability Insurance: Working Demo

A working model of the system in our final project paper. A small fleet's AI agent, the insurer's AI agent and a shipper's
AI agent negotiate **how one trucking job will be run**, and the insurer prices the liability for that exact plan.

One run takes the paper's example job (Dallas to Houston, 2 AM departure, rain overnight, Driver A) from a rate confirmation
to a signed commitment and an after-trip ELD check:

| Step | Who does it | Result on the demo job |
|---|---|---|
| Read the rate confirmation into the shared ontology | Fleet agent (light model) | Job record; unknown fields stay blank and a person confirms them |
| Pull weather, driver hours, lane data | Connectors (MCP-style, local files) | 45% overnight rain; Driver A has 5 legal hours left |
| Price the job as offered | Neural network (code) | **$71.06** vs. today's flat $48.72, with a Shapley breakdown of why |
| Generate variants and remove illegal ones | Code | Hours-of-service, unapproved driver and dock-window rules |
| Build a menu of cheaper plans | Insurer agent (standard model) + `price_plan` tool | Every price comes from the model, never from the agent |
| Audit the menu | Code | One retry, then a human underwriter |
| Negotiate the appointment | Fleet agent and shipper agent over A2A | Receiver moves 7 AM to 10 AM |
| Commit | Dispatcher (one tap) | **Leave 5 AM with Driver B: $30.37** |
| Verify after the trip | Code reading the ELD | Compliant, minor deviation, or major violation |

## What is real and what is simulated

- **Real:** the neural network pricing model (trained here on 300,000 jobs), the hard rules, the audit loop, the
  verification tiers, the A2A message flow, and the three LLM agents (live OpenAI calls when a key is set).
- **Simulated:** the data is synthetic (real job-level claims data does not exist yet, which is part of the paper's point);
  connectors read local JSON files instead of real weather/ELD/load-board APIs; the dispatcher's approval and the
  human underwriter are simulated; the company names are fictional.
- **Scripted mode:** with no API key, the three agents follow simple rules instead of calling a model. Everything else is
  identical. If a live call fails during a demo, the app switches to scripted mode automatically and says so.

## Setup in GitHub Codespaces (about 5 minutes)

1. On GitHub, click **New repository**, name it `trucking-liability-demo`, make it **Private**, tick
   **Add a README file**, and create it.
2. In the repo, click **Code > Codespaces > Create codespace on main**. A VS Code window opens in the browser.
3. Drag `trucking-liability-demo.zip` into the file Explorer on the left, then in the terminal run:
   ```bash
   unzip -o trucking-liability-demo.zip -d /tmp/demo && cp -r /tmp/demo/trucking-liability-demo/. . && rm trucking-liability-demo.zip
   ./setup.sh
   ```
   (`setup.sh` installs packages, generates the data and trains the model: under a minute.)
4. Add your OpenAI key. Easiest: create a file named `.env` in the repo folder containing
   ```
   OPENAI_API_KEY=sk-...
   ```
   `.env` is in `.gitignore`, so it is never committed. (Alternative: GitHub **Settings > Codespaces > Secrets >
   New secret** named `OPENAI_API_KEY`, give it access to this repo, then reload the codespace.)
5. Check the key and model names:
   ```bash
   python check_setup.py
   ```
   If a model fails, put model names your key can use in `.env`:
   ```
   LIGHT_MODEL=<a small, cheap model>
   STANDARD_MODEL=<a full-size model that supports tool calling>
   ```
6. Save your work to GitHub:
   ```bash
   git add -A && git commit -m "Working demo" && git push
   ```
   (Check that `git status` does not list `.env` before committing.)

## Running it

```bash
python app.py
```
Codespaces shows a pop-up for port 7860: click **Open in Browser**. (If it doesn't, open the **Ports** tab and click the
globe icon next to 7860.)

Terminal version, no browser needed:
```bash
python run_cli.py                          # live agents if a key is set
python run_cli.py --mock                   # scripted agents
python run_cli.py --eld "Major violation"  # Compliant | Minor deviation | Major violation | Unapproved driver
python run_cli.py --attack                 # prompt-injection test
```

## A 3-minute demo script for class

1. **The problem (20 s).** "Today a small fleet pays a flat premium no matter how it runs a job. This job, a 2 AM run in the
   rain with a tired driver, costs the insurer far more than a 5 AM run with a rested one, but they pay the same."
2. **Run the quote (30 s).** Click **Run the quote** with live agents on. Point at step 1: the fleet agent read the broker's
   text into the ontology. Step 3: the job as offered is **$71.06**, and the Shapley table shows why: night driving, a
   driver with few spare hours, his violations, the rain.
3. **Code vs. agents (40 s).** Step 4: code removed illegal plans (hours-of-service, an unapproved new hire). Step 5: the
   insurer agent built the menu, but it had to call `price_plan` for every price, and code audited the menu before
   it left. "The agent explains and negotiates. It never sets a price."
4. **The negotiation (40 s).** Agent columns: the fleet agent asks the shipper agent to move the appointment from 7 to 10 AM
   because it saves $21.56; the shipper accepts. Step 7: the committed plan costs **$30.37**, $40.69 less than the quote
   and $18.35 less than today's flat premium.
5. **Trust (30 s).** Change the ELD scenario to **Major violation** and rerun: the fleet ran the 2 AM plan anyway, so
   there is no coverage for that job (the insurer still pays injured third parties under MCS-90 and recovers from the
   fleet). Then tick **Inject a prompt-injection attack**: the audit catches any made-up price.
6. **The model (20 s).** Open the **Pricing model** tab: the accuracy trap (99.1% by always saying "no claim"), class
   weights, the odds correction, calibration on unseen months.

## How it maps to the course

| Course idea | Where it is |
|---|---|
| Feedforward neural network, backpropagation | `model/train.py` (`MLPClassifier`, `MLPRegressor`) |
| Imbalanced classes, class weights, accuracy trap | `model/train.py`, Pricing model tab |
| Sensitivity, precision, confusion matrix, calibration | `model/artifacts/`, Pricing model tab |
| Train/test split by time, no data leakage | `model/train.py` (months 1-18 vs. 19-24; only bid-time inputs) |
| Explainability (Shapley values) | `pricing.py` (`shapley`), step 3 |
| Multi-agent system, harness (instructions, skills, guardrails) | `agents.py` |
| Tool use / MCP | `price_plan` tool in `pipeline.py`; enrichment step |
| A2A, Agent Cards | `a2a.py`, `agent_cards/` |
| Ontology (schema, unknown is not safe) | `ontology.py`, Ontology tab |
| Audit loop, human in the loop | `audit.py`, `pipeline.py` |
| Model routing and cost per task | light vs. standard tier, step 9 |

## Files

```
app.py              web demo (Gradio)
run_cli.py          same demo in the terminal
pipeline.py         one quote, start to finish
agents.py           the three agents: live (OpenAI Responses API) and scripted
pricing.py          neural network pricing + Shapley values
planning.py         variants and hard rules
audit.py            menu audit and human-review triggers
verify.py           after-trip ELD verification tiers
ontology.py         shared schema
a2a.py, agent_cards/  agent-to-agent messages and Agent Cards
data/generate_data.py, model/train.py   synthetic data and training
data/demo/          the demo job: rate confirmation, drivers, weather, ELD scenarios
check_setup.py      tests your key and model names
```

## Troubleshooting

- **"Live agents failed ... Showing the scripted agents instead."** Run `python check_setup.py`; usually a model name your
  key can't use. Set `LIGHT_MODEL` / `STANDARD_MODEL` in `.env`.
- **The menu went to a human underwriter.** The live agent failed the audit twice (for example, it typed a price instead
  of copying the tool's). That is the safety net working; rerun, or use a stronger `STANDARD_MODEL`.
- **No model file.** Run `./setup.sh` again.
- Live agents' wording and menu choices vary run to run; the prices never do, because they come from code.
