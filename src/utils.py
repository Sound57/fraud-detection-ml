def risk_category(prob: float) -> str:
    if prob > 0.9:
        return "🔴 CRITICAL FRAUD"
    elif prob > 0.7:
        return "🟠 HIGH RISK"
    elif prob > 0.4:
        return "🟡 MEDIUM RISK"
    else:
        return "🟢 LOW RISK"