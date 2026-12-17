"""Searching an operations handbook: keywords, meaning, both, and a second look.

14 made-up handbook sections, 24 questions with labelled answers, and 14 questions that the
handbook does not answer.  Everything runs on a laptop with two small open models.

    keywords   BM25, the standard word-matching score
    meaning    cosine similarity of all-MiniLM-L6-v2 embeddings
    both       the two rankings combined (reciprocal rank fusion)
    second look   the top 10 of "both", reordered by a small model that reads question and passage together

The corpus, the questions and the BM25 settings come from the tutoring-center-analytics project.

    python experiment.py
"""
import json, pathlib, re
from collections import Counter
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
STOP = set("a an the of to in for on at is are was were be been and or but if "
           "with by from as that this it its we you your our their they them "
           "how what when where which who do does can will would should".split())

def tok(s):
    return [w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP]

DOCS = {
    "tuition": """Tuition and payment schedule. Enrollment is billed monthly in
        advance on the first business day. The standard rate covers two sessions
        per week; a one-session plan is available at a reduced monthly rate.
        Families paying for a full term in advance receive a discount. Payment is
        by card on file or bank transfer. There is no registration fee after the
        initial assessment.""",
    "refunds": """Withdrawal and refunds. A family withdrawing mid-month is
        refunded the unused portion pro rata from the date written notice is
        received. Notice by text message does not count as written notice; it
        must be email or a signed form. Prepaid term balances are refunded in
        full less sessions already attended.""",
    "assessment": """Initial assessment. Every new student sits a written
        assessment before the first session. It takes about ninety minutes and
        establishes which grade levels the student has gaps in. The result
        determines the starting point in the curriculum sequence, not the
        student's school grade. Reassessment happens every six months.""",
    "scheduling": """Session scheduling and attendance. Students attend on fixed
        weekday slots chosen at enrollment. A missed session may be made up
        within the same calendar month if space allows. Three consecutive
        unexcused absences trigger a call from the center director. The center
        closes for two weeks in late December.""",
    "curriculum": """Curriculum sequence. Material is organised in strands rather
        than by school grade: number sense, operations, fractions and
        proportional reasoning, algebra readiness, algebra, geometry, and
        precalculus topics. A student works the strand where the assessment
        found gaps, which is frequently two or three years below their school
        placement.""",
    "instructors": """Instructor hiring and training. Instructors are hired for
        mathematical fluency first and taught the delivery method here.
        Onboarding is sixteen hours across two weeks, half of it shadowing.
        Every instructor is certified on a strand before working with students in
        it. Instructor to student ratio on the floor is one to three.""",
    "progress": """Progress reporting to families. Families receive a written
        progress summary every six weeks showing strands completed, mastery
        checks passed, and current placement. The summary is emailed and also
        discussed at a fifteen-minute conference twice per term. Parents
        frequently ask whether progress is measured against the school
        curriculum; it is not.""",
    "marketing": """Marketing and lead handling. Inbound leads arrive by phone,
        the website form, and walk-in. Every lead is logged the same day with
        source attribution. A lead is contacted within two business hours during
        opening times. The first conversation books an assessment; it does not
        quote a price beyond the published rate.""",
    "referrals": """Referral programme. Existing families who refer a new
        enrolled student receive a credit against the following month. The
        referred family receives a waived assessment. Credits are applied
        automatically once the referred student completes a second month.
        Referral is the single largest source of new enrollment.""",
    "safeguarding": """Student safety and supervision. No student is left
        unsupervised on the floor. Sign-out is to a named adult on the
        authorised list only, verified by photo identification for anyone not
        previously seen. Incidents of any kind are recorded in writing the same
        day and reported to the owner within twenty four hours.""",
    "technology": """Systems and data. Enrollment, attendance and billing live in
        the franchise management system. Marketing analytics come from the
        website and the advertising console. Staff must not export student
        records to personal devices. Access is removed the day an instructor
        leaves.""",
    "complaints": """Handling family complaints. A complaint is acknowledged the
        same day and answered within two business days. The director owns the
        response; instructors do not negotiate rates, schedules, or refunds. A
        complaint about instruction quality triggers a review of the student's
        recent mastery checks before any reply is sent.""",
    "trial": """Trial sessions. A prospective family may book a single trial
        session after the assessment. The trial is charged at a nominal rate
        which is credited against the first month if the family enrolls. Trials
        are scheduled into the same slots as regular sessions and count against
        floor capacity.""",
    "capacity": """Floor capacity and staffing levels. Capacity is set by
        instructor hours, not by seats. Each instructor covers three students
        concurrently. Peak demand is the first six weeks of the school year and
        the weeks before major examinations. Staffing for peak is planned eight
        weeks ahead.""",
}

QUERIES = [
    ("how much does it cost", ["tuition"], True),
    ("what is the monthly price for two sessions a week", ["tuition"], False),
    ("can we get money back if we stop halfway through the month", ["refunds"], True),
    ("is a text message enough to cancel", ["refunds"], False),
    ("what happens on the first visit before lessons start", ["assessment"], True),
    ("how long is the initial assessment", ["assessment"], False),
    ("my child missed a class can they make it up", ["scheduling"], False),
    ("are you open over the holidays", ["scheduling"], True),
    ("why is my seventh grader doing fifth grade material", ["curriculum", "assessment"], True),
    ("what order are the topics taught in", ["curriculum"], False),
    ("how many students does one teacher handle", ["instructors", "capacity"], False),
    ("what training do new tutors get", ["instructors"], False),
    ("when do parents hear how their child is doing", ["progress"], True),
    ("how often are progress reports sent", ["progress"], False),
    ("how quickly should we call someone who enquired", ["marketing"], False),
    ("where do new families come from", ["marketing", "referrals"], True),
    ("do we give anything to families who send us friends", ["referrals"], True),
    ("who is allowed to pick a student up", ["safeguarding"], True),
    ("where is attendance recorded", ["technology"], False),
    ("can I take the student list home", ["technology"], True),
    ("a parent is upset about their tutor what do I do", ["complaints"], True),
    ("can an instructor agree to a discount", ["complaints", "tuition"], True),
    ("can someone try a session before signing up", ["trial"], False),
    ("how far ahead do we hire for the busy period", ["capacity"], False),
]

# The handbook says nothing about these.  The right reaction is to say so and ask a person.
NO_ANSWER = [
    "do you teach piano", "is there parking behind the building", "what is the wifi password", "can I book the room for a birthday party",
    "do you offer lessons in Spanish", "who won the employee award last year", "how do I reset the alarm code", "which school has the best football team",
    "do you sell calculators", "what is the dress code for instructors", "is lunch provided on training days", "how many vacation days do I get",
    "can my daughter bring her laptop", "do you have a center in Atlanta",
]
SIZES = [15, 25, 35, 45, 60, 90, 200]

def chunk(docs, n):
    """Windows of n words with 50% overlap."""
    out, owner = [], []
    for name, text in docs.items():
        w = text.split()
        if n >= len(w): out.append(" ".join(w)); owner.append(name); continue
        step = max(1, n // 2)
        for i in range(0, len(w), step):
            part = w[i:i + n]
            if len(part) < max(8, n // 3) and i: break
            out.append(" ".join(part)); owner.append(name)
    return out, owner

def bm25(chunks, k1=1.5, b=0.75):
    D = [tok(c) for c in chunks]; L = np.array([len(d) for d in D], float); tf = [Counter(d) for d in D]
    df = Counter(t for d in D for t in set(d)); N = len(D); idf = {t: np.log(1 + (N - n + .5) / (n + .5)) for t, n in df.items()}
    def score(q):
        s = np.zeros(N)
        for t in tok(q):
            for i, c in enumerate(tf):
                if c.get(t): s[i] += idf[t] * c[t] * (k1 + 1) / (c[t] + k1 * (1 - b + b * L[i] / L.mean()))
        return s
    return score

def fuse(lists, k=60):
    out = np.zeros(len(lists[0]))
    for s in lists:
        r = np.empty(len(s), int); r[np.argsort(-s, kind="stable")] = np.arange(len(s)); out += 1 / (k + r + 1)
    return out

def top_docs(s, owner, k=5):
    seen = []
    for i in np.argsort(-s, kind="stable"):
        if owner[i] not in seen: seen.append(owner[i])
        if len(seen) == k: break
    return seen

def metrics(tops):
    r5 = [sum(d in g for d in t) / len(g) for t, (_, g, _) in zip(tops, QUERIES)]
    r1 = [float(t[0] in g) for t, (_, g, _) in zip(tops, QUERIES)]
    rr = [max([1 / (i + 1) for i, d in enumerate(t) if d in g] or [0]) for t, (_, g, _) in zip(tops, QUERIES)]
    return r5, r1, rr

def ci(v, seed=0, n=4000):
    g = np.random.default_rng(seed); v = np.array(v, float); m = v[g.integers(0, len(v), (n, len(v)))].mean(1)
    return [round(float(v.mean()), 4), round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]

def main():
    import torch; torch.set_num_threads(3)
    from sentence_transformers import SentenceTransformer, CrossEncoder
    enc = SentenceTransformer("all-MiniLM-L6-v2", device="cpu"); ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device="cpu")
    qs = [q for q, _, _ in QUERIES]; allq = qs + NO_ANSWER; EQ = enc.encode(allq, normalize_embeddings=True, show_progress_bar=False)
    sweep, detail = [], {}
    for n in SIZES:
        ch, owner = chunk(DOCS, n); ED = enc.encode(ch, normalize_embeddings=True, show_progress_bar=False); kw = bm25(ch)
        A = [kw(q) for q in allq]; B = [ED @ e for e in EQ]; F = [fuse([a, b]) for a, b in zip(A, B)]
        R, best = [], []
        for q, f in zip(allq, F):
            cand = np.argsort(-f, kind="stable")[:10]; s = ce.predict([(q, ch[i]) for i in cand], show_progress_bar=False)
            z = np.full(len(ch), -1e9); z[cand] = s; R.append(z); best.append(float(np.max(s)))
        row = {"words": n, "chunks": len(ch)}
        for name, S in (("keywords", A), ("meaning", B), ("both", F), ("second look", R)):
            tops = [top_docs(s, owner) for s in S[: len(qs)]]; r5, r1, rr = metrics(tops)
            row[name] = {"recall5": ci(r5), "top1": ci(r1), "mrr": round(float(np.mean(rr)), 4), "tops": tops, "r5": r5, "r1": r1}
        ans, no = np.array(best[: len(qs)]), np.array(best[len(qs):])
        row["best_score"] = {"answerable": [round(x, 3) for x in ans.tolist()], "no_answer": [round(x, 3) for x in no.tolist()], "auc": round(float((ans[:, None] > no[None, :]).mean()), 4)}
        kb = np.array([a.max() for a in A]); mb = np.array([b.max() for b in B])
        row["auc_keywords"] = round(float(((kb[: len(qs)][:, None] > kb[len(qs):][None]) + .5 * (kb[: len(qs)][:, None] == kb[len(qs):][None])).mean()), 4)
        row["auc_meaning"] = round(float((mb[: len(qs)][:, None] > mb[len(qs):][None]).mean()), 4)
        sweep.append(row)
    def diff(a, b, key, n):
        r = next(x for x in sweep if x["words"] == n); return ci(np.array(r[a][key]) - np.array(r[b][key]), seed=1)
    out = {"sections": len(DOCS), "questions": len(qs), "no_answer": len(NO_ANSWER), "judgements": sum(len(g) for _, g, _ in QUERIES), "sweep": sweep,
           "second_minus_keywords_top1": diff("second look", "keywords", "r1", 45), "second_minus_keywords_recall5": diff("second look", "keywords", "r5", 45), "meaning_minus_keywords_recall5": diff("meaning", "keywords", "r5", 45),
           "docs": {k: " ".join(v.split()) for k, v in DOCS.items()}, "queries": [[q, g, h] for q, g, h in QUERIES], "no_answer_questions": NO_ANSWER, "stop": sorted(STOP)}
    (HERE / "results.json").write_text(json.dumps(out, indent=1))
    for r in sweep: print(r["words"], r["chunks"], {k: (r[k]["recall5"], r[k]["top1"]) for k in ("keywords", "meaning", "both", "second look")}, "auc", r["best_score"]["auc"], r["auc_keywords"], r["auc_meaning"])
    print({k: v for k, v in out.items() if "minus" in k})

if __name__ == "__main__":
    main()
