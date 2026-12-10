"""Build CricSense_Viva_Guide_Days1-8.pdf: Days 1-6 guide + Part II (Days 7-8, MLOps).

The Days 1-6 PDF is kept as it is (its pages 4-25); this script writes a new cover,
a contents page covering both parts, and the Part II chapters in the same style,
then merges them.

Needs reportlab and pypdf (not project dependencies; use any Python):
    pip install reportlab pypdf
    python docs/viva/build_guide_days7_8.py
"""

import io
from pathlib import Path

from pypdf import PdfReader, PdfWriter
from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    CondPageBreak,
    Flowable,
    Frame,
    KeepTogether,
    PageBreak,
    PageTemplate,
    Paragraph,
    Preformatted,
    Spacer,
    Table,
    TableStyle,
)

HERE = Path(__file__).resolve().parent
PART1 = HERE / "CricSense_Viva_Guide_Days1-6.pdf"
OUT = HERE / "CricSense_Viva_Guide_Days1-8.pdf"
FIRST_PART2_PAGE = 26          # Part I occupies pages 1-25

# ---------------------------------------------------------------- style
FONTS = Path("C:/Windows/Fonts")
for name, file in [("Calibri", "calibri.ttf"), ("Calibri-Bold", "calibrib.ttf"),
                   ("Calibri-Italic", "calibrii.ttf"), ("Calibri-BoldItalic", "calibriz.ttf"),
                   ("Consolas", "consola.ttf")]:
    pdfmetrics.registerFont(TTFont(name, str(FONTS / file)))
pdfmetrics.registerFontFamily("Calibri", normal="Calibri", bold="Calibri-Bold",
                              italic="Calibri-Italic", boldItalic="Calibri-BoldItalic")

BLUE = colors.HexColor("#1F63B0")
HEAD = colors.HexColor("#2A62A8")
INK = colors.HexColor("#2B2F36")
GREY = colors.HexColor("#6B7280")
STRIPE = colors.HexColor("#F4F6F9")
GRID = colors.HexColor("#D5DBE5")
CODE_BG = colors.HexColor("#F1F3F5")
OPEN_BG = colors.HexColor("#EAF2FB")
Q_BG = colors.HexColor("#FDF5E8")
Q_BAR = colors.HexColor("#D9AE5F")

S = {
    "h1": ParagraphStyle("h1", fontName="Calibri-Bold", fontSize=22, leading=27, textColor=BLUE,
                         spaceAfter=10),
    "h2": ParagraphStyle("h2", fontName="Calibri-Bold", fontSize=14, leading=18, textColor=INK,
                         spaceBefore=12, spaceAfter=6, keepWithNext=1),
    "h3": ParagraphStyle("h3", fontName="Calibri-Bold", fontSize=11.5, leading=15, textColor=INK,
                         spaceBefore=8, spaceAfter=4, keepWithNext=1),
    "body": ParagraphStyle("body", fontName="Calibri", fontSize=10.5, leading=15, textColor=INK,
                           spaceAfter=6),
    "bullet": ParagraphStyle("bullet", fontName="Calibri", fontSize=10.5, leading=15,
                             textColor=INK, leftIndent=14, bulletIndent=4, spaceAfter=3),
    "cell": ParagraphStyle("cell", fontName="Calibri", fontSize=9.5, leading=12.5, textColor=INK),
    "cellh": ParagraphStyle("cellh", fontName="Calibri-Bold", fontSize=9.5, leading=12.5,
                            textColor=colors.white),
    "code": ParagraphStyle("code", fontName="Consolas", fontSize=8.6, leading=11.5,
                           textColor=INK),
    "caption": ParagraphStyle("caption", fontName="Calibri-Italic", fontSize=9, leading=12,
                              textColor=GREY, alignment=TA_CENTER, spaceAfter=8),
    "q": ParagraphStyle("q", fontName="Calibri-Bold", fontSize=10.5, leading=14, textColor=INK,
                        spaceAfter=4),
    "a": ParagraphStyle("a", fontName="Calibri", fontSize=10.5, leading=14.5, textColor=INK),
    "title": ParagraphStyle("title", fontName="Calibri-Bold", fontSize=30, leading=36,
                            textColor=INK, alignment=TA_CENTER, spaceAfter=10),
    "subtitle": ParagraphStyle("subtitle", fontName="Calibri", fontSize=15, leading=20,
                               textColor=GREY, alignment=TA_CENTER, spaceAfter=10),
    "toc1": ParagraphStyle("toc1", fontName="Calibri-Bold", fontSize=11.5, leading=15,
                           textColor=INK),
    "toc2": ParagraphStyle("toc2", fontName="Calibri", fontSize=9.5, leading=12,
                           textColor=INK, leftIndent=14),
    "tocpart": ParagraphStyle("tocpart", fontName="Calibri-Bold", fontSize=10, leading=13,
                              textColor=BLUE),
}
WIDTH = A4[0] - 2 * 62


def P(text, style="body"):
    return Paragraph(text, S[style])


def B(text):
    return Paragraph(text, S["bullet"], bulletText="•")


def C(text):
    return f'<font name="Consolas" size="9.5">{text}</font>'


def code(text):
    t = Table([[Preformatted(text.strip("\n"), S["code"])]], colWidths=[WIDTH - 10])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), CODE_BG),
                           ("LEFTPADDING", (0, 0), (-1, -1), 8),
                           ("TOPPADDING", (0, 0), (-1, -1), 6),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    return KeepTogether([t, Spacer(1, 6)])


def table(header, rows, widths, bold_rows=()):
    data = [[Paragraph(h, S["cellh"]) for h in header]]
    for i, r in enumerate(rows):
        cells = [Paragraph(f"<b>{c}</b>" if i in bold_rows else str(c), S["cell"]) for c in r]
        data.append(cells)
    total = sum(widths)
    t = Table(data, colWidths=[WIDTH * w / total for w in widths], repeatRows=1)
    style = [("BACKGROUND", (0, 0), (-1, 0), HEAD),
             ("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("LINEBELOW", (0, 0), (-1, -1), 0.4, GRID),
             ("BOX", (0, 0), (-1, -1), 0.4, GRID),
             ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]
    for i in range(2, len(data), 2):
        style.append(("BACKGROUND", (0, i), (-1, i), STRIPE))
    t.setStyle(TableStyle(style))
    return [t, Spacer(1, 8)]


def open_code(files):
    text = ("<b>Open in the code:</b> "
            + " · ".join(f'<font name="Consolas" size="9">{f}</font>' for f in files))
    t = Table([[Paragraph(text, S["cell"])]], colWidths=[WIDTH - 10])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), OPEN_BG),
                           ("LINEBEFORE", (0, 0), (0, -1), 2.5, HEAD),
                           ("LEFTPADDING", (0, 0), (-1, -1), 8),
                           ("TOPPADDING", (0, 0), (-1, -1), 6),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 7)]))
    return [t, Spacer(1, 8)]


def qa(q, a):
    t = Table([[[Paragraph(f"Q. {q}", S["q"]), Paragraph(a, S["a"])]]],
              colWidths=[WIDTH - 10])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), Q_BG),
                           ("LINEBEFORE", (0, 0), (0, -1), 2.5, Q_BAR),
                           ("LEFTPADDING", (0, 0), (-1, -1), 9),
                           ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                           ("TOPPADDING", (0, 0), (-1, -1), 7),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    return KeepTogether([t, Spacer(1, 3)])


def questions(pairs):
    out = [CondPageBreak(90), P("Likely viva questions", "h3")]
    return out + [qa(q, a) for q, a in pairs]


# ---------------------------------------------------------------- diagram
def flow_diagram():
    d = Drawing(WIDTH, 270)
    box_fill = colors.HexColor("#EAF2FB")

    def box(x, y, w, label, note=None, fill=box_fill, h=30):
        d.add(Rect(x, y, w, h, rx=4, ry=4, fillColor=fill, strokeColor=HEAD, strokeWidth=0.8))
        d.add(String(x + w / 2, y + (h - 11 if note else h / 2 - 3), label,
                     fontName="Calibri-Bold", fontSize=9, textAnchor="middle", fillColor=INK))
        if note:
            d.add(String(x + w / 2, y + 6, note, fontName="Calibri", fontSize=7.3,
                         textAnchor="middle", fillColor=GREY))
        return (x + w / 2, y, y + h)

    def arrow(x1, y1, x2, y2):
        d.add(Line(x1, y1, x2, y2, strokeColor=GREY, strokeWidth=0.9))
        if x1 == x2:                                   # vertical: arrowhead pointing down/up
            s = -1 if y2 < y1 else 1
            d.add(Polygon([x2, y2, x2 - 3, y2 - 6 * s, x2 + 3, y2 - 6 * s],
                          fillColor=GREY, strokeColor=GREY))
        else:                                          # horizontal, pointing right
            d.add(Polygon([x2, y2, x2 - 6, y2 + 3, x2 - 6, y2 - 3],
                          fillColor=GREY, strokeColor=GREY))

    def line(x1, y1, x2, y2):
        d.add(Line(x1, y1, x2, y2, strokeColor=GREY, strokeWidth=0.9))

    w = 100
    # row 1: data
    box(25, 230, w, "ingest", "retries=3, back-off 2/10/30 s")
    box(185, 230, w, "validate", "no retries: fail fast")
    box(345, 230, w, "persist", "Parquet (only valid data)")
    arrow(125, 245, 185, 245)
    arrow(285, 245, 345, 245)
    # fan-out bus to the trainers
    centers = [47, 144, 241, 324]
    line(395, 230, 395, 213)
    line(centers[0], 213, 395, 213)
    names = [("train_win_prob", "concurrent .submit()"), ("train_final_score", "concurrent"),
             ("train_timeseries", "concurrent"), ("train_clustering", "roles first")]
    for cx, (n, note) in zip(centers, names, strict=True):
        arrow(cx, 213, cx, 196)
        box(cx - 45, 166, 90, n, note)
    # dependants of clustering
    arrow(324, 166, 324, 140)
    line(324, 152, 422, 152)
    arrow(422, 152, 422, 140)
    box(279, 110, 90, "train_association")
    box(374, 110, 96, "train_recommender")
    # collector bus to the gate
    for cx in centers[:3]:
        line(cx, 166, cx, 92)
    line(324, 110, 324, 92)
    line(422, 110, 422, 92)
    line(47, 92, 422, 92)
    arrow(75, 92, 75, 72)
    box(25, 42, w, "deepchecks_gate", "blocking quality gate")
    box(185, 42, w, "register", "version + champion/challenger")
    box(345, 42, w, "notify", "Discord summary")
    arrow(125, 57, 185, 57)
    arrow(285, 57, 345, 57)
    d.add(String(WIDTH / 2, 14, "Any task fails → flow ends Failed → on_failure hook posts to Discord; "
                 "nothing is registered, the API keeps the last good models.",
                 fontName="Calibri-Italic", fontSize=8.5, textAnchor="middle", fillColor=GREY))
    return d


# ---------------------------------------------------------------- page templates
class Doc(BaseDocTemplate):
    """Records the page of every h1/h2 heading (for the contents page)."""

    def __init__(self, buf, footer, first_page, **kw):
        super().__init__(buf, pagesize=A4, leftMargin=62, rightMargin=62, topMargin=58,
                         bottomMargin=62, **kw)
        self.footer, self.first_page, self.headings = footer, first_page, []
        frame = Frame(self.leftMargin, self.bottomMargin, self.width, self.height, id="f")
        self.addPageTemplates([PageTemplate("p", [frame], onPage=self._decorate)])

    def _decorate(self, canv, doc):
        if not self.footer:
            return
        canv.saveState()
        canv.setStrokeColor(colors.HexColor("#DDDDDD"))
        canv.setLineWidth(0.5)
        canv.line(56, 44, A4[0] - 56, 44)
        canv.setFont("Calibri", 8.5)
        canv.setFillColor(GREY)
        canv.drawString(56, 32, self.footer)
        canv.drawRightString(A4[0] - 56, 32, str(self.first_page + doc.page - 1))
        canv.restoreState()

    def afterFlowable(self, f):
        if isinstance(f, Paragraph) and f.style.name in ("h1", "h2"):
            self.headings.append((f.style.name, f.getPlainText(),
                                  self.first_page + self.page - 1))


def build(story, footer, first_page) -> tuple[bytes, list]:
    # Never leave a section heading alone at the bottom of a page.
    spaced = []
    for f in story:
        if isinstance(f, Paragraph) and f.style.name == "h2":
            spaced.append(CondPageBreak(140))
        spaced.append(f)
    story = spaced
    buf = io.BytesIO()
    doc = Doc(buf, footer, first_page, title="CricSense AI viva study guide",
              author="CricSense AI team")
    doc.build(story)
    return buf.getvalue(), doc.headings


# ---------------------------------------------------------------- Part II content
def chapter9():
    s = [P("9. Day 7: experiment tracking and the model registry", "h1"),
         P("<b>Question:</b> how do we keep a record of every model we tried, save the chosen ones so "
           "they can be reproduced, and decide safely whether a newly trained model should replace "
           "the one in production? This is the brief's <b>“save and version the model”</b> and "
           "<b>“run multiple experiments, compare model versions”</b> requirement."),
         *open_code(["src/cricket/evaluation/tracking.py", "src/cricket/models/registry.py",
                     "tests/unit/test_registry.py", "reports/experiments.csv", "models/"]),
         P("9.1 Experiment tracking", "h2"),
         P("An <b>experiment</b> is one training run of one candidate: its <b>parameters</b> "
           "(alpha, num_leaves…), its <b>metrics</b> (train and validation) and its <b>artifacts</b> "
           "(the saved model). Tracking them answers “which model did best, with which settings, "
           "and is the improvement real?”. Every training function calls "
           f"{C('log_experiment(task, model, params, metrics)')}, which writes to two places:"),
         *table(["Sink", "What it gives us", "Our numbers"], [
             ["reports/experiments.csv (long format: one row per metric)",
              "Durable, no dependencies, committed with the code, pivots straight into report tables",
              "176 runs across 7 tasks"],
             ["MLflow (SQLite database mlruns.db)",
              "A UI to sort, filter and compare runs side by side; one experiment per task",
              "71 runs from two pipeline runs"],
         ], [3, 4, 2]),
         B("View the runs: " + C("mlflow ui --backend-store-uri sqlite:///mlruns.db") +
           " → http://127.0.0.1:5000."),
         B("<b>Tracking must never break training.</b> Any MLflow error becomes a warning "
           "(tested with an invalid tracking URI); the CSV row is still written."),
         B("<b>Thread safety.</b> The pipeline trains four models at once in threads. "
           f"{C('mlflow.start_run()')} keeps one global “active run”, so two threads could write "
           f"into each other's run. We use {C('MlflowClient')} with explicit run ids, and a lock "
           "around the CSV append."),
         P("9.2 Reproducibility: what we store with every model", "h2"),
         P("To rebuild a model exactly you need the same <b>code</b>, <b>data</b>, <b>environment</b> "
           "and <b>randomness</b>. Each version's metadata.json pins all four:"),
         code("""
{ "task": "win_prob",  "version": "v20261209-153240",
  "model_name": "lgbm_monotone",
  "metrics":   {"roc_auc": 0.9198, "log_loss": 0.375, ...},   <- test season 2026
  "data_hash": "7700692fec83",       <- SHA-256 of every raw JSON file (data)
  "git_sha":   "57e849c",            <- commit that trained it (code)
  "libs": {"sklearn": "1.7.2", "lightgbm": "4.7.0", ...}      <- environment
}                                       random_state = 42 everywhere (randomness)
"""),
         P("<b>Evidence it works:</b> the second pipeline run re-scored the first run's models on the "
           "same test season and got identical numbers (AUC 0.9198, MAE 13.99, points captured 0.706). "
           "Same data hash + fixed seeds = bit-for-bit reproducible training."),
         P("9.3 The registry: immutable versions and a production pointer", "h2"),
         code("""
models/win_prob/
├── v20261209-153240/      bundle.joblib  (model + features + lookup tables)
│                          metadata.json  (metrics, data hash, git sha, libs)
├── v20261209-153644/      ...            a newer version, never overwrites an old one
└── production.json        {"version": "v20261209-153644", "metric": "roc_auc",
                            "metric_value": 0.9198, "previous": "v20261209-153240"}
"""),
         B("<b>Immutable versions:</b> a version folder is written once ("
           + C("mkdir(exist_ok=False)") + "). Any past model can be reloaded exactly as it was."),
         B("<b>Timestamp versioning</b> (v + UTC time) instead of semantic versions (1.2.0): "
           "retraining is automatic, so there is no human deciding major/minor; time order is "
           "what we need for rollback."),
         B("<b>One mutable file:</b> production.json. It is written to a temp file and then renamed "
           "(an atomic operation), so the API can never read half a file."),
         B("<b>Small bundles (26–201 KB):</b> training DataFrames are stripped before saving "
           f"({C('TRANSIENT_KEYS')}). Shipping data inside a model bloats the image and leaks data."),
         P("9.4 Champion/challenger, done fairly", "h2"),
         P("The model in production is the <b>champion</b>; a newly trained one is the "
           "<b>challenger</b>. The challenger is promoted only if it is <b>at least as good</b> on "
           "the task's promotion metric. This stops an automated weekly retrain from silently "
           "shipping a worse model."),
         *table(["Task", "Promotion metric", "Direction"], [
             ["win_prob", "test ROC-AUC", "higher is better"],
             ["final_score", "test MAE (runs)", "lower is better"],
             ["timeseries (next-over runs)", "test MAE", "lower is better"],
             ["clustering", "batting silhouette", "higher is better"],
             ["recommender", "test points captured", "higher is better"],
             ["association", "none (descriptive)", "always promoted"],
         ], [3, 3, 2]),
         P("<b>The fairness problem (we implemented the fix):</b> the champion's stored score was "
           "measured on the test season of its day. If new data arrives, the challenger is tested on a "
           "different season, so comparing the two stored numbers compares apples with oranges. "
           f"Before promoting, {C('register')} <b>re-scores the champion on the challenger's test "
           "set</b> and compares both on the same data. The stored value is only a fallback "
           "(clustering, or a champion whose feature set changed)."),
         P("9.5 Rollback and safe-deployment strategies", "h2"),
         P(f"{C('rollback(task)')} points production.json back at the previous version. Nothing is "
           "retrained or deleted; the API picks it up with " + C("POST /admin/reload") + " or a restart."),
         *table(["Strategy", "Idea", "Do we use it?"], [
             ["Champion/challenger", "Replace only if at least as good offline", "Yes"],
             ["Rollback", "Re-point to a previous immutable version", "Yes"],
             ["Shadow deployment", "New model gets real traffic, but its answers are only logged",
              "Future work (prediction log makes it possible)"],
             ["A/B test", "Split users between models, compare a business metric", "No (no users)"],
             ["Canary release", "Send 5% of traffic to the new model first, then ramp up", "No"],
         ], [2.2, 4, 2.4]),
         P("9.6 Serialisation and its security risk", "h2"),
         P("Models are saved with <b>joblib</b> (pickle, plus efficient numpy arrays and compression). "
           "<b>Unpickling can execute arbitrary code</b>, so a model file is as dangerous as a program. "
           "The API only loads bundles from models/, which only the training pipeline writes, and "
           "never accepts model files from users. Pickles also depend on library internals, which is "
           "why the exact scikit-learn/LightGBM versions are pinned and stored in the metadata."),
     ]
    s += questions([
        ("How would you reproduce the production model from three months ago?",
         "Its metadata.json has the git SHA (code), the data hash (data), the library versions "
         "(environment), and seeds are fixed. Check out the commit, verify the hash, install the "
         "pinned versions, retrain. Or simply load the immutable version folder."),
        ("Why both a CSV and MLflow?",
         "MLflow gives an interactive comparison UI. The CSV is a durable, dependency-free record "
         "that is committed with the code and pivots straight into the report."),
        ("What is champion/challenger, and what was unfair about the simple version?",
         "Promote a new model only if it is at least as good as production. Comparing stored scores "
         "is unfair when the test season changes, so we re-score the champion on the challenger's "
         "test set first."),
        ("Is joblib safe?",
         "Only for files you created yourself. Unpickling runs code, so the API never loads "
         "user-supplied model files."),
        ("Why timestamp versions and not 1.0, 1.1…?",
         "Retraining is automatic and frequent; time order is what rollback needs, and nobody "
         "is deciding what counts as a major change."),
    ])
    return s


def chapter10():
    s = [PageBreak(), P("10. Day 7: orchestration with Prefect", "h1"),
         P("<b>Question:</b> how do we turn “run these scripts in order” into a pipeline that runs on "
           "a schedule, retries what can be retried, stops on bad data, alerts us, and never breaks "
           "production? This is <b>Objective 3</b> of the brief."),
         *open_code(["flows/training_flow.py", "tests/unit/test_flow.py",
                     "scripts/reliability_experiment.py", "reports/reliability.csv"]),
         P("10.1 Flows, tasks and the DAG", "h2"),
         P("A <b>task</b> (" + C("@task") + ") is one unit of work with its own state, retries, "
           "timeout and logs. A <b>flow</b> (" + C("@flow") + ") calls tasks; each call of the flow "
           "is a <b>flow run</b> visible in the Prefect UI. Data passed between tasks defines a "
           "<b>DAG</b> (directed acyclic graph) of dependencies:"),
         flow_diagram(),
         P("Figure 9. The training pipeline (python -m flows.training_flow, 3 min 10 s end to end).",
           "caption"),
         *table(["Why this order", ""], [
             ["validate before persist", "Bad data never reaches data/processed/ (the roadmap wrote "
              "Parquet first; we changed it)"],
             ["4 trainings concurrent", "win prob, final score, time series and clustering do not "
              "depend on each other: " + C(".submit()") + " returns a future, " + C(".result()")
              + " waits for it"],
             ["clustering first for two tasks", "association rules and the recommender need the "
              "player roles"],
             ["register last", "Only after every model trained and passed the gate; a failure "
              "anywhere earlier promotes nothing"],
         ], [2.2, 6]),
         P("10.2 Task states", "h2"),
         code("""
Scheduled -> Pending -> Running -> Completed
                           |-> Failed     your code raised an exception
                           |-> Crashed    the infrastructure died (killed, out of memory)
                           |-> Cancelled  someone stopped it
with retries:  Running -> Failed attempt -> AwaitingRetry -> Retrying -> Completed
"""),
         P("10.3 Retries: transient versus deterministic failures", "h2"),
         P("Retries only help with <b>transient</b> faults: a network blip, a locked file, a remote "
           "server briefly down. They fail once and then work. <b>Deterministic</b> faults, like a "
           "delivery with 9 runs off the bat, fail the same way every time; retrying wastes time and "
           "delays the alert."),
         *table(["Task", "Retries", "Why"], [
             ["ingest", "3, waits 2 s, 10 s, 30 s (back-off)", "Reading files/network can fail "
              "briefly; growing waits give the fault time to clear without hammering it"],
             ["validate", "0", "Bad data is deterministic: fail fast and alert"],
             ["train_*", "1, timeout 1800 s", "Covers a one-off resource hiccup; a hung task "
              "eventually fails instead of blocking forever"],
         ], [1.5, 2.6, 4.5]),
         P("<b>Measured:</b> every ingest attempt was made to fail with probability 0.3; 50 runs per "
           "setting (" + C("scripts/reliability_experiment.py") + "):"),
         *table(["Retries", "Succeeded", "Measured success", "Theory 1 − 0.3^(retries+1)"], [
             ["0", "33 / 50", "66%", "70.0%"],
             ["1", "47 / 50", "94%", "91.0%"],
             ["3", "50 / 50", "100%", "99.2%"],
         ], [1, 1.5, 2, 3], bold_rows=(2,)),
         P("Three demonstrations for the report: (1) " + C("SIMULATE_FLAKY_INGEST=1") + ": the first "
           "ingest attempt fails, “Retry 1/3 will start 2 second(s) from now”, the flow completes; "
           "(2) one ball edited to 9 runs: validate fails immediately, the flow is Failed, the alert "
           "fires, no model is registered and nothing is written; (3) the table above."),
         P("10.4 Concurrency, timeouts and idempotency", "h2"),
         B("<b>Concurrency:</b> Prefect's default task runner uses a thread pool. LightGBM, NumPy and "
           "scikit-learn release Python's GIL in their heavy loops, so the four trainings overlap."),
         B("<b>Timeout caveat (Prefect warns about it):</b> a thread cannot be killed mid-computation, "
           "so a timeout marks the task failed only when the blocking call returns. A hard kill "
           "needs process-based runners (Dask/Ray) or separate containers."),
         B("<b>Idempotency:</b> running a step twice gives the same result with no extra side "
           "effects. persist overwrites the same Parquet files; each register creates a new "
           "immutable folder and promotion is one atomic file write, so a re-run can never corrupt "
           "production."),
         P("10.5 Hooks, alerting and secrets", "h2"),
         P("The flow has " + C("on_completion") + ", " + C("on_failure") + " and " + C("on_crashed")
           + " hooks. They post to a <b>Discord webhook</b> (a URL that accepts messages); the flow "
           "also posts a training summary. The URL lives in " + C(".env") + " (git-ignored) and in "
           "GitHub Secrets, because anyone with it can post to the channel. A notification failure "
           "is swallowed: an alert must never fail the pipeline it reports on (tested)."),
         code("""
Training summary (data 7700692fec83)
• win_prob: v20261209-153644 PROMOTED (roc_auc=0.9198 vs champion 0.9198)
• final_score: v20261209-153644 PROMOTED (mae=13.9873 vs champion 13.9873)
• association: v20261209-153645 PROMOTED
"""),
         P("10.6 Caching, deployments and scheduling", "h2"),
         B("<b>cache_policy=NO_CACHE:</b> Prefect 3 caches a task result by hashing its inputs. Our "
           "inputs are DataFrames with 80,000 rows: hashing them is wasted work, and a training "
           "run should always train."),
         B("<b>Deployment:</b> " + C("python -m flows.training_flow --serve") + " registers "
           "“weekly-retrain” with the cron schedule " + C("0 3 * * 1") + " (Mondays 03:00) and "
           "runs it. " + C("serve") + " is one long-running process; the alternative is "
           "<b>workers and work pools</b>, where a server hands runs to separate machines/containers."),
         B("<b>Prefect vs cron:</b> cron only starts a script. Prefect adds per-step state, retries, "
           "logs and history in a UI, concurrency, alert hooks and parameterised runs. "
           "<b>Prefect vs Airflow:</b> Airflow needs DAGs declared up front and heavier "
           "infrastructure; Prefect flows are ordinary Python functions."),
         P("10.7 Highlight: a dependency bug that stopped the pipeline", "h2"),
         *table(["Step", "What happened"], [
             ["Symptom", "The very first flow run never reached the first task: Prefect's local "
              "server answered every request with HTTP 500"],
             ["Diagnosis", "Traceback inside FastAPI's built-in telemetry: " + C("get_logger()")
              + " takes 1 positional argument but 3 were given"],
             ["Root cause", "OpenTelemetry 1.46 made the " + C("version") + " argument "
              "keyword-only; FastAPI 0.165 still passes it positionally. Prefect's server is a "
              "FastAPI app, and so is ours"],
             ["Fix", "Pin " + C("opentelemetry-api<1.46") + " in requirements/base.txt (with the "
              "reason) and in the lock file"],
             ["Lesson", "Same as the scikit-learn 1.7.2 pin for DeepChecks: unpinned transitive "
              "dependencies break working code. Pin, and write down why"],
         ], [1.4, 6.6]),
    ]
    s += questions([
        ("Why does ingest retry but validate doesn't?",
         "Retries fix transient faults. Invalid data fails identically every time, so retrying "
         "only delays the alert. Fail fast."),
        ("What happens to the API if training fails?",
         "Nothing. Registration happens only at the end, after the gate. A failed run never touches "
         "production.json, so the API keeps serving the last good models."),
        ("Failed vs Crashed?",
         "Failed: our code raised an exception. Crashed: the infrastructure died (killed process, "
         "out of memory) before the code could report anything."),
        ("How did you quantify reliability?",
         "Simulated a 30% failure rate per attempt and ran 50 flows per setting: 66% success with no "
         "retries, 100% with 3 (theory 70% and 99.2%)."),
        ("Is your pipeline idempotent?",
         "Yes: persisted tables are overwritten, model versions are new immutable folders, and "
         "promotion is one atomic write. Re-running never corrupts production."),
    ])
    return s


def chapter11():
    s = [PageBreak(), P("11. Day 8: serving the models with FastAPI", "h1"),
         P("<b>Question:</b> how do other programs (a website, an app, a teammate's notebook) get "
           "predictions from our models in real time? This is <b>Objective 1</b>: real-time "
           "predictions, different input types, efficient model loading, logging, a maintainable "
           "structure."),
         *open_code(["api/main.py", "api/deps.py", "api/schemas.py", "api/routers/",
                     "tests/api/", "scripts/benchmark_api.py"]),
         P("11.1 The endpoints (REST)", "h2"),
         P("<b>REST:</b> each URL is a <b>resource</b>, the HTTP method says what to do (GET reads, "
           "POST sends data to be processed), and the server is <b>stateless</b>: every request "
           "carries everything needed, so any copy of the server can answer it."),
         *table(["Method and path", "Input type", "Model"], [
             ["POST /predict/win-probability", "JSON body", "classification (WP5)"],
             ["GET /predict/win-probability/quick?target=181&amp;score=120…", "numeric query params",
              "classification"],
             ["POST /predict/final-score", "JSON body", "regression + 80% range"],
             ["POST /predict/next-overs", "JSON body (runs per over)", "time series, recursive"],
             ["GET /players/search, /players/{name}/role, /players/roles", "query / path params",
              "clustering (+ PCA coordinates)"],
             ["GET /matchups/rules, /matchups/head-to-head", "query params", "association rules"],
             ["POST /recommend/fantasy-xi", "JSON body (two squads)", "recommender"],
             ["POST /upload/match", "file upload: Cricsheet JSON", "win-prob curve per over"],
             ["POST /upload/score-batch", "file upload: CSV", "batch final-score predictions"],
             ["GET /health, GET /models, POST /admin/reload", "header token for reload",
              "operations"],
         ], [4.2, 2.6, 2.4]),
         P("Swagger UI at <b>/docs</b> is generated automatically from the code (OpenAPI) and is our "
           "demo front-end: every endpoint can be tried from the browser."),
         P("11.2 FastAPI, ASGI and def vs async def", "h2"),
         B("<b>FastAPI = Starlette + Pydantic.</b> Starlette handles HTTP (routing, middleware); "
           "Pydantic validates the input against typed schemas and serialises the output."),
         B("<b>ASGI vs WSGI:</b> WSGI (Flask, Django classic) handles one request per worker "
           "thread synchronously. ASGI is the async successor: one process can wait on many "
           "connections at once. Uvicorn is the ASGI server that runs our app."),
         B("<b>Our endpoints are plain def:</b> prediction is CPU-bound. FastAPI runs " + C("def")
           + " endpoints in a thread pool, so a slow prediction does not block the event loop. "
           + C("async def") + " is for waiting on I/O (databases, HTTP calls). Uploads are "
           + C("async") + " because reading the file is I/O."),
         P("11.3 Validation and status codes", "h2"),
         P("Pydantic schemas reject impossible input <b>before</b> it reaches a model. A model given "
           "11 wickets or ball 121 would silently return a confident-looking wrong answer."),
         *table(["Code", "Meaning", "Our example"], [
             ["200", "OK", "Any valid prediction"],
             ["400", "The request could not be parsed at all", "Uploaded file is not JSON / not CSV"],
             ["403", "Forbidden", "/admin/reload with a wrong token, or no token configured"],
             ["404", "Resource not found", "Unknown player; head-to-head pair with < 20 balls"],
             ["413", "Payload too large", "Upload over 2 MB, or CSV over 5,000 rows"],
             ["422", "Parsed fine, but breaks the schema or a rule", "11 wickets; runs_last3 > runs; "
              "a projection before over 5; duplicate names in squads"],
             ["503", "Service unavailable", "That task has no production model loaded"],
         ], [0.8, 3, 4.6]),
         P("<b>Decided states are answered, not rejected.</b> The roadmap returned 422 for "
           "score ≥ target. We route every request through the Day 3 rule layer "
           f"({C('predict_win_prob')}): target reached → 1.0, all out or overs used up → 0.0, with "
           + C('"decided": true') + " in the response. Only impossible states get a 422."),
         P("11.4 Loading models once: lifespan and dependency injection", "h2"),
         B("<b>Lifespan:</b> at startup the app loads every production bundle into "
           + C("app.state.store") + "; requests only read from memory. A missing model is a "
           "warning at startup and a 503 for its endpoints, not a crash of the whole API."),
         B("<b>Dependency injection:</b> endpoints declare " + C("store = Depends(get_store)")
           + " instead of reaching for a global. Tests replace it with "
           + C("app.dependency_overrides[get_store] = FakeStore") + ", so 46 endpoint tests run "
           "with fake models and no training at all."),
         B("<b>Hot reload:</b> " + C("POST /admin/reload") + " re-reads production.json after the "
           "pipeline promotes a model. It is disabled unless " + C("ADMIN_TOKEN") + " is set and "
           "compares tokens with " + C("secrets.compare_digest") + " (constant time, so the "
           "response time does not leak how many characters were right)."),
         P("11.5 Latency: does loading once matter?", "h2"),
         *table(["Case (uvicorn, 1 worker, 300 requests)", "p50 ms", "p95 ms"], [
             ["POST /predict/win-probability, model in memory", "4.2", "5.3"],
             ["POST /predict/final-score", "5.0", "6.0"],
             ["POST /predict/next-overs (16 chained predictions)", "22.3", "27.6"],
             ["win prob with the model loaded from disk per request (no HTTP)", "6.8", "8.2"],
             ["loading all 6 production bundles", "49.7", "101.8"],
         ], [6, 1, 1]),
         P("<b>p50</b> is the median request; <b>p95</b> is the time 95% of requests beat, which "
           "shows the slow tail users notice. Honest reading: our bundles are small (≤ 201 KB), so "
           "loading one model per request costs only ~7 ms extra, not the “hundreds of ms” the "
           "roadmap predicted. Loading the whole store costs 50–100 ms per request. Loading at "
           "startup takes disk I/O out of the request path, whatever the model size."),
         P("11.6 Files, batches, logging and monitoring", "h2"),
         B("<b>File uploads</b> use multipart/form-data. The file is read with a cap (2 MB + 1 byte), "
           "so an oversized upload is never fully loaded into memory."),
         B("<b>Online vs batch inference:</b> the JSON endpoints answer one state at a time "
           "(online); /upload/score-batch scores a whole CSV, and a bad row gets its own error "
           "message instead of failing the batch."),
         B("<b>Middleware</b> wraps every request: one log line with request id, method, path, "
           "status and milliseconds, plus " + C("X-Request-ID") + " and " + C("X-Process-Time-ms")
           + " headers to trace a request across services."),
         B("<b>Prediction log</b> (" + C("logs/predictions.jsonl") + "): every input and output with "
           "the model version. Comparing live inputs with the training data later reveals "
           "<b>drift</b>; it is also what a shadow deployment would compare."),
         P("11.7 Training–serving skew and scaling", "h2"),
         P("<b>Training–serving skew</b> is when the API computes features differently from training, "
           "so the model sees inputs it was never trained on. The API calls the same functions that "
           "built the training data (" + C("chase_features") + ", " + C("score_features") + ", "
           + C("over_features") + ", the recommender snapshot) and the same venue alias map. "
           "<b>Scaling:</b> the service is stateless and models are read-only, so it scales "
           "horizontally: more Uvicorn workers, or more containers behind a load balancer."),
    ]
    s += questions([
        ("Why FastAPI over Flask?",
         "Typed request validation with Pydantic, automatic OpenAPI/Swagger docs, async support, "
         "and dependency injection that makes testing with fake models easy."),
        ("What is the difference between 400 and 422?",
         "400: the request could not be parsed (a file that is not JSON). 422: it parsed, but "
         "violates the schema or a rule (10 wickets)."),
        ("How do you load models efficiently?",
         "Once, at startup in the lifespan handler, into app.state. Requests reuse the in-memory "
         "objects: 4 ms per win-probability request."),
        ("How do you test the API without trained models?",
         "Dependency overrides swap the model store for a fake one with predictable outputs; "
         "separate integration tests (8) run against the real models."),
        ("How do you prevent training–serving skew?",
         "One feature function for training and serving, the same alias map, and tests that the "
         "API's answers match the model's."),
        ("Why log predictions?",
         "They are the input for monitoring: drift detection, and comparing a new model in shadow "
         "mode against the champion on real traffic."),
    ])
    return s


def chapter12():
    s = [PageBreak(), P("12. MLOps quick-revision question bank", "h1")]
    s += [qa(q, a) for q, a in [
        ("What does the pipeline do, in one sentence?",
         "Prefect flow: ingest (retries) → validate (fail fast) → persist → train 6 models "
         "(4 in parallel) → quality gate → register with champion/challenger → Discord summary."),
        ("Where is every experiment recorded?",
         "reports/experiments.csv (176 runs, 7 tasks) and MLflow (mlruns.db, one experiment per task)."),
        ("What is in a model version?",
         "bundle.joblib (model, features, lookup tables) and metadata.json (metrics, data hash, "
         "git SHA, library versions). Folders are immutable; production.json points at one."),
        ("How is a new model promoted?",
         "Only if at least as good as the champion re-scored on the same test season. Association "
         "rules have no metric and are always promoted."),
        ("How do you roll back?",
         "rollback(task) re-points production.json at the previous version; then /admin/reload."),
        ("What is the data hash?",
         "SHA-256 over every raw file's name and bytes (first 12 hex characters): it identifies "
         "the exact data a model was trained on."),
        ("Transient vs deterministic failure?",
         "Transient goes away on retry (network blip); deterministic does not (bad data). Retry "
         "the first, fail fast on the second."),
        ("Retries in numbers?",
         "30% failure per attempt: 66% success without retries, 100% with 3 (theory 70%, 99.2%)."),
        ("How are you alerted?",
         "Flow hooks post success/failure to a Discord webhook; the URL is a secret in .env."),
        ("Why NO_CACHE?",
         "Prefect would hash large DataFrame inputs to build cache keys; training should always run."),
        ("What three input types does the API handle?",
         "JSON bodies, numeric query parameters and file uploads (Cricsheet JSON and CSV)."),
        ("What happens if a model is missing?",
         "The API still starts; that model's endpoints return 503; /health lists it as missing."),
        ("What latency do you get?",
         "Win probability p50 4.2 ms, p95 5.3 ms on one worker; next overs 22 ms (16 chained "
         "predictions)."),
        ("What did the OpenTelemetry bug teach you?",
         "Unpinned transitive dependencies break working code: Prefect's server returned 500 on "
         "every request until OpenTelemetry was pinned below 1.46."),
        ("How many tests now?",
         "304: unit, data, ML, flow and API tests (46 with fake models, 8 integration with the "
         "real ones)."),
        ("Biggest MLOps limitations so far?",
         "The DeepChecks gate is a placeholder until Day 9; thread-based timeouts cannot kill a "
         "hung training; no shadow/canary deployment; MLflow on a local SQLite file."),
    ]]
    return s


# ---------------------------------------------------------------- front matter
PART1_TOC = [
    ("0. The big picture", 4, [("Dataset", 4), ("Six ML tasks, one per brief requirement", 4),
                               ("The protocol every supervised model follows", 4),
                               ("Code layout (the design rule)", 5)]),
    ("1. Day 1: data ingestion and cleaning", 6, [
        ("1.1 From JSON to three tables", 6), ("1.2 Cricket rules the code must encode", 6),
        ("1.3 Data-quality issues and what we did (the cleaning steps)", 6),
        ("1.4 The clean-match rule", 7)]),
    ("2. Day 2: data validation and exploratory analysis", 8, [
        ("2.1 Data contracts with pandera", 8),
        ("2.2 Exploratory data analysis: what it told us", 8)]),
    ("3. Day 3: live win probability (classification)", 10, [
        ("3.1 Dataset and features", 10), ("3.2 Experiments and metrics", 10),
        ("3.3 Concepts behind the models", 10),
        ("3.4 Highlight: the wickets blind spot and how we recovered", 11)]),
    ("4. Day 4: final-score regression and time series", 13, [
        ("4.1 Final score (regression)", 13), ("4.2 Time series A: next-over runs", 14),
        ("4.3 Time series B: the season scoring trend (classical)", 14)]),
    ("5. Day 5: player roles (PCA + clustering) and matchup rules", 16, [
        ("5.1 Player statistics", 16), ("5.2 Pipeline: standardise → PCA → K-Means", 16),
        ("5.3 The roles found", 16), ("5.4 Highlight: roles that do not depend on luck", 17),
        ("5.5 Association rules: matchups", 17)]),
    ("6. Day 6: Fantasy XI recommender", 19, [
        ("6.1 What kind of recommender is it?", 19), ("6.2 Layer 1: the label (fantasy points)", 19),
        ("6.3 Point-in-time features (the leakage rule)", 19),
        ("6.4 Layer 2: the scorers RS1–RS4", 20),
        ("6.5 Ridge vs LightGBM: why the simpler model wins", 20),
        ("6.6 Layer 3: constrained selection", 21), ("6.7 Serving and limitations", 21)]),
    ("7. Concepts that run through every day", 23, [
        ("7.1 Data leakage (five forms we met)", 23), ("7.2 Overfitting and regularisation", 23),
        ("7.3 Baselines", 23), ("7.4 Behavioural tests and model selection", 23),
        ("7.5 Training–serving skew", 23), ("7.6 Testing pyramid (218 tests at Day 6)", 23)]),
    ("8. Quick-revision question bank (Days 1–6)", 24, []),
]


class TocLine(Flowable):
    """'Title . . . . . . page' on one line: dot leaders sized to the gap."""

    def __init__(self, text, page, style):
        super().__init__()
        self.text, self.page, self.style = text, str(page), style
        self.indent = style.leftIndent
        self.height = style.leading + 2.5

    def wrap(self, aw, ah):
        self.width = aw
        return aw, self.height

    def draw(self):
        c, st = self.canv, self.style
        y = 3
        c.setFont(st.fontName, st.fontSize)
        c.setFillColor(st.textColor)
        c.drawString(self.indent, y, self.text)
        c.drawRightString(self.width, y, self.page)
        x0 = self.indent + pdfmetrics.stringWidth(self.text, st.fontName, st.fontSize) + 6
        x1 = self.width - pdfmetrics.stringWidth(self.page, st.fontName, st.fontSize) - 6
        c.setFillColor(colors.HexColor("#9AA3AF"))
        x = x0 + (4.5 - x0 % 4.5)                 # dots aligned on a common grid
        while x < x1:
            c.drawString(x, y, ".")
            x += 4.5


def toc_line(text, page, style):
    return TocLine(text, page, style)


def front_matter(part2_headings):
    cover = [Spacer(1, 190), P("CricSense AI", "title"),
             P("Viva study guide: Days 1–8", "subtitle"),
             P("Data pipeline · validation · win probability · final score · time series · player "
               "roles · matchup rules · fantasy XI recommender · experiment tracking · model "
               "registry · Prefect orchestration · FastAPI serving", "subtitle"),
             Spacer(1, 70)]
    how = Table([[Paragraph("How to use this guide", S["cellh"])],
                 [Paragraph("<b>Part I (chapters 0–8, Days 1–6)</b> builds the models: each chapter "
                            "explains the <b>concept</b>, shows <b>what we built and what we found</b> "
                            "(our real numbers), points to the <b>files to open</b>, and ends with "
                            "<b>likely viva questions</b>. <b>Part II (chapters 9–12, Days 7–8)</b> "
                            "turns them into a system: experiment tracking and versioning, an "
                            "automated pipeline, and an API. Chapter 12 is the MLOps question bank.",
                            S["cell"])],
                 [Paragraph("Numbers come from " + C("reports/*.csv") + ", "
                            + C("docs/report-notes.md") + ", notebooks 01–06 and the pipeline/API "
                            "runs of 9 December 2026. If the data or the models change, re-check "
                            "them there. Part I pages keep their original “Days 1–6” footer.",
                            S["cell"])]], colWidths=[WIDTH])
    how.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), HEAD),
                             ("BACKGROUND", (0, 2), (-1, 2), STRIPE),
                             ("BOX", (0, 0), (-1, -1), 0.4, GRID),
                             ("LINEBELOW", (0, 0), (-1, -1), 0.4, GRID),
                             ("TOPPADDING", (0, 0), (-1, -1), 5),
                             ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    story = cover + [how, PageBreak(),
                     Paragraph("Contents", ParagraphStyle("c", parent=S["h1"], spaceAfter=6)),
                     P("PART I · BUILDING THE MODELS (DAYS 1–6)", "tocpart"), Spacer(1, 3)]
    for chap, page, secs in PART1_TOC:
        story += [Spacer(1, 4), toc_line(chap, page, S["toc1"])]
        story += [toc_line(t, p, S["toc2"]) for t, p in secs]
    story += [Spacer(1, 10), P("PART II · MLOPS (DAYS 7–8)", "tocpart"), Spacer(1, 3)]
    for level, text, page in part2_headings:
        if level == "h1":
            story += [Spacer(1, 4), toc_line(text, page, S["toc1"])]
        else:
            story.append(toc_line(text, page, S["toc2"]))
    return story


def main() -> None:
    part2 = chapter9() + chapter10() + chapter11() + chapter12()
    footer = "CricSense AI · Viva study guide · Days 7–8"
    part2_pdf, headings = build(part2, footer, FIRST_PART2_PAGE)

    def page_footer(n):
        return "CricSense AI · Viva study guide · Days 1–8"

    front_pdf, _ = build(front_matter(headings), page_footer(0), 1)
    front = PdfReader(io.BytesIO(front_pdf))
    if len(front.pages) != 3:
        raise RuntimeError(f"front matter must be exactly 3 pages, got {len(front.pages)}")

    writer = PdfWriter()
    # The cover has no footer in the original: re-render page 1 from a footer-less build.
    cover_only, _ = build(front_matter(headings)[:6], "", 1)
    writer.add_page(PdfReader(io.BytesIO(cover_only)).pages[0])
    for p in front.pages[1:]:
        writer.add_page(p)
    for p in PdfReader(str(PART1)).pages[3:]:
        writer.add_page(p)
    for p in PdfReader(io.BytesIO(part2_pdf)).pages:
        writer.add_page(p)
    writer.add_metadata({"/Title": "CricSense AI viva study guide: Days 1-8",
                         "/Author": "CricSense AI team"})
    with OUT.open("wb") as f:
        writer.write(f)
    print(f"{OUT} ({len(writer.pages)} pages)")
    for level, text, page in headings:
        print(f"{'  ' if level == 'h2' else ''}{text} .... {page}")


if __name__ == "__main__":
    main()
