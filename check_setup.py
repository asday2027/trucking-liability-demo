"""Check that the API key and both model names work before a live demo.

Run:  python check_setup.py
"""
import json
import sys

from config import ARTIFACTS, HAS_KEY, LIGHT_MODEL, STANDARD_MODEL


def main():
    ok = True
    print("Pricing model trained:", "yes" if (ARTIFACTS / "pricing_model.joblib").exists() else
          "NO -> run: python data/generate_data.py && python model/train.py")
    if not HAS_KEY:
        print("OPENAI_API_KEY: not found. Add it as a Codespaces secret (or in a .env file). "
              "The demo still runs with scripted agents.")
        return 1
    print("OPENAI_API_KEY: found")
    from openai import OpenAI
    client = OpenAI()
    for label, model in [("Light", LIGHT_MODEL), ("Standard", STANDARD_MODEL)]:
        try:
            r = client.responses.create(model=model, input="Reply with the single word OK.")
            print(f"{label} model {model}: works (replied {r.output_text.strip()[:20]!r})")
        except Exception as e:
            ok = False
            print(f"{label} model {model}: FAILED -> {type(e).__name__}: {e}")
    try:
        tool = {"type": "function", "name": "price_plan", "description": "Price a plan.",
                "parameters": {"type": "object", "properties": {"departure": {"type": "string"}},
                               "required": ["departure"], "additionalProperties": False}}
        r = client.responses.create(model=STANDARD_MODEL, input="Price a 05:00 departure with the price_plan tool.",
                                    tools=[tool])
        called = [o for o in r.output if getattr(o, "type", None) == "function_call"]
        print("Tool calling:", f"works ({called[0].name}({json.loads(called[0].arguments)}))" if called
              else "model answered without calling the tool (try again or use a stronger STANDARD_MODEL)")
    except Exception as e:
        ok = False
        print(f"Tool calling: FAILED -> {type(e).__name__}: {e}")
    if not ok:
        print("\nFix: set LIGHT_MODEL / STANDARD_MODEL to models your key can use, e.g. in .env:\n"
              "  LIGHT_MODEL=<a small model>\n  STANDARD_MODEL=<a full-size model>")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
