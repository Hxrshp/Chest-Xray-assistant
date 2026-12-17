import sys


def compare_scans(baseline_probs, followup_probs, threshold=5.0):
    rows = []
    improved = 0
    worsened = 0
    stable = 0

    all_labels = sorted(set(baseline_probs.keys()) | set(followup_probs.keys()))
    for label in all_labels:
        base_val = round(float(baseline_probs.get(label, 0.0)), 2)
        follow_val = round(float(followup_probs.get(label, 0.0)), 2)
        delta = round(follow_val - base_val, 2)

        if delta <= -threshold:
            status = "Improved"
            improved += 1
        elif delta >= threshold:
            status = "Worsened"
            worsened += 1
        else:
            status = "Stable"
            stable += 1

        if (40.0 <= base_val <= 60.0) or (40.0 <= follow_val <= 60.0):
            confidence = "Low Confidence - Review Recommended"
        else:
            confidence = "Normal"

        rows.append({
            "Pathology": label,
            "Baseline (%)": base_val,
            "Follow-up (%)": follow_val,
            "Change (%)": delta,
            "Status": status,
            "Confidence": confidence,
        })

    rows.sort(key=lambda r: abs(r["Change (%)"]), reverse=True)

    if worsened > improved:
        overall = "Overall Worsening Detected"
    elif improved > worsened:
        overall = "Overall Improvement Detected"
    elif worsened > 0 and worsened == improved:
        overall = "Mixed Progression - Clinical Review Needed"
    else:
        overall = "Clinically Stable Across All Pathologies"

    summary = {
        "overall_status": overall,
        "improved_count": improved,
        "worsened_count": worsened,
        "stable_count": stable,
        "top_change": rows[0] if rows else None,
    }
    return rows, summary


if __name__ == "__main__":
    from model import ChestXrayModel
    from validator import validate_xray

    if len(sys.argv) < 3:
        print("Usage: python compare.py <baseline_xray> <followup_xray>")
        sys.exit(1)

    ok1, msg1, img1 = validate_xray(sys.argv[1])
    ok2, msg2, img2 = validate_xray(sys.argv[2])
    if not ok1 or not ok2:
        print(f"Baseline: {msg1}\nFollow-up: {msg2}")
        sys.exit(1)

    engine = ChestXrayModel()
    base_res = engine.predict(img1)
    follow_res = engine.predict(img2)
    rows, summary = compare_scans(base_res["probabilities"], follow_res["probabilities"])

    print(f"\nOverall: {summary['overall_status']}")
    print(f"Improved: {summary['improved_count']} | Worsened: {summary['worsened_count']} | Stable: {summary['stable_count']}\n")
    for r in rows:
        sign = "+" if r["Change (%)"] > 0 else ""
        print(f"{r['Pathology']:<20} {r['Baseline (%)']:>6.2f}% -> {r['Follow-up (%)']:>6.2f}% ({sign}{r['Change (%)']:>6.2f}%) | {r['Status']:<8} | {r['Confidence']}")