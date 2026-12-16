"""CodeAlpha Task 1: Credit Scoring Model (Random Forest + Flask)."""
from pathlib import Path
import pandas as pd
from flask import Flask, render_template_string, request
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

COLS = ["checking", "duration", "history", "purpose", "amount", "savings", "employment",
        "rate", "personal", "debtors", "residence", "property", "age", "plans",
        "housing", "credits", "job", "dependents", "phone", "foreign", "target"]

CHOICES = {
    "checking": ("Checking account balance (DM)", {"A11": "Below 0", "A12": "0 to 199", "A13": "200 or more", "A14": "No checking account"}),
    "history": ("Credit history", {"A30": "No credits taken", "A31": "All paid at this bank", "A32": "Paying on time", "A33": "Paid late before", "A34": "Critical account"}),
    "savings": ("Savings (DM)", {"A61": "Below 100", "A62": "100 to 499", "A63": "500 to 999", "A64": "1000 or more", "A65": "Unknown or none"}),
    "employment": ("Time in current job", {"A71": "Unemployed", "A72": "Under 1 year", "A73": "1 to 3 years", "A74": "4 to 6 years", "A75": "7 years or more"}),
}
NUMBERS = {  # name: (label, min, max, default)
    "amount": ("Loan amount (DM)", 250, 20000, 2500),
    "duration": ("Loan length (months)", 4, 72, 24),
    "age": ("Age", 19, 75, 30),
    "rate": ("Installment rate (1 low, 4 high)", 1, 4, 2),
}
FEATURES = list(CHOICES) + list(NUMBERS) + ["monthly"]

data = pd.read_csv(Path(__file__).with_name("german.data"), sep=r"\s+", names=COLS)
data["monthly"] = data["amount"] / data["duration"]  # engineered feature
X, y = data[FEATURES], (data["target"] == 2).astype(int)  # 1 = bad credit risk
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
model = Pipeline([
    ("prep", ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), list(CHOICES))], remainder="passthrough")),
    ("forest", RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced", random_state=42)),
]).fit(X_tr, y_tr)
pred = model.predict(X_te)
METRICS = {
    "Precision": precision_score(y_te, pred, zero_division=0),
    "Recall": recall_score(y_te, pred),
    "F1-score": f1_score(y_te, pred),
    "ROC-AUC": roc_auc_score(y_te, model.predict_proba(X_te)[:, 1]),
}

PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>CreditLens</title>
<link href="https://fonts.googleapis.com/css2?family=Sora:wght@400;600;700&display=swap" rel="stylesheet">
<style>
:root{--ink:#0f1a3a;--blue:#3347d6;--mint:#0f9d76;--coral:#e0493e;--line:#d9def0}
*{box-sizing:border-box}body{margin:0;background:#f3f5fc;color:var(--ink);font:15px/1.5 Sora,system-ui,sans-serif}
header{background:var(--ink);color:#fff;padding:40px 24px 110px}
.wrap{max-width:1080px;margin:auto}h1{font-size:clamp(2rem,5vw,3.2rem);margin:0;line-height:1.15}
header p{color:#b9c3ee;margin:8px 0 0}
.grid{display:grid;grid-template-columns:3fr 2fr;gap:20px;margin:-70px auto 40px;padding:0 20px;max-width:1120px;align-items:start}
.panel{background:#fff;border-radius:18px;padding:26px;box-shadow:0 16px 40px #0f1a3a1a}
.side{position:sticky;top:16px;display:grid;gap:20px;text-align:center}
h2{font-size:1.1rem;margin:0 0 16px}fieldset{border:0;padding:0;margin:0 0 20px}legend{font-weight:600;margin-bottom:8px}
.chips{display:flex;flex-wrap:wrap;gap:8px}.chips input{position:absolute;opacity:0}
.chips span{display:block;border:1.5px solid var(--line);border-radius:30px;padding:7px 15px;cursor:pointer;transition:.15s}
.chips input:checked+span{background:var(--blue);border-color:var(--blue);color:#fff}
.chips input:focus-visible+span{outline:3px solid #9aa6ff}
.slide{display:block;margin-bottom:18px;font-weight:600}.slide output{float:right;color:var(--blue)}
input[type=range]{width:100%;accent-color:var(--blue)}
button{border:0;border-radius:12px;font:600 1rem Sora,sans-serif;cursor:pointer}
.go{width:100%;padding:15px;background:var(--blue);color:#fff}
.samples{display:flex;gap:8px;margin-bottom:20px;flex-wrap:wrap}.samples button{background:#eceffc;color:var(--ink);padding:9px 14px;font-size:.85rem}
svg{width:100%;max-width:300px}#needle{transform-origin:100px 100px;transform:rotate(-90deg);transition:transform 1s cubic-bezier(.3,1.4,.5,1)}
.score{font-size:3rem;font-weight:700;line-height:1}
.bar{display:grid;grid-template-columns:120px 1fr;gap:10px;align-items:center;text-align:left;font-size:.82rem;margin:8px 0}
.bar i{display:block;height:9px;border-radius:9px;background:var(--blue)}
.metrics{display:grid;grid-template-columns:1fr 1fr;gap:16px}.metrics b{display:block;font-size:1.6rem}
@media(max-width:820px){.grid{grid-template-columns:1fr}.side{position:static}}
@media(prefers-reduced-motion:reduce){ #needle{transition:none}}
</style></head><body>
<header><div class="wrap"><h1>CreditLens</h1><p>See how risky a loan looks before you approve it.</p></div></header>
<main class="grid">
<form class="panel" method="post">
<h2>Applicant details</h2>
<div class="samples"><button type="button" onclick="fill(['A13','A32','A64','A75',1500,12,45,2])">Try a steady applicant</button>
<button type="button" onclick="fill(['A11','A34','A61','A72',12000,60,22,4])">Try a stretched applicant</button></div>
{% for name,(label,options) in choices.items() %}<fieldset><legend>{{label}}</legend><div class="chips">
{% for code,text in options.items() %}<label><input type="radio" name="{{name}}" value="{{code}}" {% if form.get(name,options|list|first)==code %}checked{% endif %}><span>{{text}}</span></label>{% endfor %}
</div></fieldset>{% endfor %}
{% for name,(label,lo,hi,default) in numbers.items() %}<label class="slide">{{label}} <output>{{form.get(name,default)}}</output>
<input type="range" name="{{name}}" min="{{lo}}" max="{{hi}}" value="{{form.get(name,default)}}" oninput="this.previousElementSibling.value=this.value"></label>{% endfor %}
<button class="go">Check credit risk</button></form>
<div class="side">
<section class="panel" aria-live="polite">
<svg viewBox="0 0 200 115" role="img" aria-label="Risk dial">
<g fill="none" stroke-width="18"><path d="M20 100A80 80 0 0 1 60 30.7" stroke="#0f9d76"/><path d="M60 30.7A80 80 0 0 1 140 30.7" stroke="#f0ae2c"/><path d="M140 30.7A80 80 0 0 1 180 100" stroke="#e0493e"/></g>
<path id="needle" d="M96 100L100 32L104 100Z" fill="#0f1a3a"/><circle cx="100" cy="100" r="8" fill="#0f1a3a"/></svg>
{% if risk is none %}<p>Fill in the details and check the risk to move the dial.</p>
{% else %}<div class="score" style="color:var({{'--coral' if risk>=50 else '--mint'}})">{{risk}}</div>
<h2>{{'Higher risk: review carefully' if risk>=50 else 'Lower risk'}}</h2><p>Model risk score out of 100</p>{% endif %}
</section>
<section class="panel"><h2>What the model relies on most</h2>
{% for label,width in factors %}<div class="bar"><span>{{label}}</span><i style="width:{{width}}%"></i></div>{% endfor %}</section>
<section class="panel"><h2>Test performance</h2><div class="metrics">
{% for name,value in metrics.items() %}<div><b>{{'%.2f'|format(value)}}</b>{{name}}</div>{% endfor %}</div></section>
</div></main>
<script>
function fill(v){['checking','history','savings','employment'].forEach((n,i)=>document.querySelector(`[name=${n}][value=${v[i]}]`).checked=true);
['amount','duration','age','rate'].forEach((n,i)=>{const e=document.querySelector(`[name=${n}]`);e.value=v[i+4];e.oninput()});}
{% if risk is not none %}setTimeout(()=>document.getElementById('needle').style.transform='rotate({{risk*1.8-90}}deg)',100);{% endif %}
</script></body></html>"""

# overall importance of each input, for the chart on the page
_names = model["prep"].get_feature_names_out()
_weights = model["forest"].feature_importances_
_labels = {**{k: v[0].split(" (")[0] for k, v in CHOICES.items()},
           **{k: v[0].split(" (")[0] for k, v in NUMBERS.items()}, "monthly": "Monthly payment"}
_totals = {f: sum(w for n, w in zip(_names, _weights) if n.split("__")[1].split("_")[0] == f) for f in FEATURES}
FACTORS = [(_labels[f], round(100 * w / max(_totals.values())))
           for f, w in sorted(_totals.items(), key=lambda t: -t[1])[:5]]

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def home():
    risk = None
    if request.method == "POST":
        row = {k: request.form[k] for k in CHOICES}
        row.update({k: int(request.form[k]) for k in NUMBERS})
        row["monthly"] = row["amount"] / row["duration"]
        risk = round(100 * model.predict_proba(pd.DataFrame([row])[FEATURES])[0, 1])
    return render_template_string(PAGE, choices=CHOICES, numbers=NUMBERS, form=request.form,
                                  risk=risk, metrics=METRICS, factors=FACTORS)

if __name__ == "__main__":
    app.run(debug=True, port=5001)
