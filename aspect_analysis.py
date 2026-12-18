import re

ASPECTS = {
    "Acting": ["acting", "actor", "actors", "actress", "cast", "performance"],
    "Story": ["story", "plot", "storyline", "ending", "script"],
    "Direction": ["director", "direction", "directing"],
    "Soundtrack": ["music", "soundtrack", "score", "songs"],
    "Visual Effects": ["visual effects", "cgi", "graphics", "cinematography"],
    "Dialogue": ["dialogue", "dialog", "conversation"],
    "Pacing": ["pacing", "pace", "slow", "fast-paced"]
}


def analyze_aspects(pipeline, text):
    clauses = re.split(
        r"[.!?;\n]+|\b(?:but|however|although|whereas|while|yet)\b",
        text,
        flags=re.IGNORECASE
    )

    results = []

    for aspect, keywords in ASPECTS.items():
        evidence = []

        for clause in clauses:
            clause = clause.strip(" ,")

            if not clause:
                continue

            matched = any(
                re.search(
                    r"\b" + re.escape(keyword) + r"\b",
                    clause,
                    flags=re.IGNORECASE
                )
                for keyword in keywords
            )

            if matched:
                prediction = str(pipeline.predict([clause])[0])

                evidence.append({
                    "text": clause,
                    "sentiment": prediction
                })

        labels = {item["sentiment"] for item in evidence}

        if not labels:
            sentiment = "Not mentioned"
        elif len(labels) > 1:
            sentiment = "Mixed"
        else:
            sentiment = next(iter(labels)).capitalize()

        results.append({
            "aspect": aspect,
            "sentiment": sentiment,
            "evidence": evidence
        })

    return results
