"""
Step 5: Action Layer — Automated Decision Support & Next-Best-Action Engine.
Maps NLP intent, sentiment/urgency, and Risk Level to concrete banking operational actions.
"""


def recommend_actions(query_text: str, nlp_result: dict, risk_result: dict) -> list[dict]:
    """Return prioritized operational actions for support agents or automated workflows."""
    intent = nlp_result["intent"]
    sentiment = nlp_result["sentiment"]
    risk_level = risk_result["risk_level"]
    text_lower = query_text.lower()

    actions = []

    if intent == "Fraud/Unauthorized" or risk_level == "High":
        actions.append({
            "action": "Block Card / Freeze Channel Immediately",
            "priority": "Critical",
            "owner": "Automated Security / Fraud Ops",
            "reason": "Prevent further unauthorized debits under RBI Zero-Liability window.",
        })
        actions.append({
            "action": "Raise Chargeback & Dispute Ticket",
            "priority": "High",
            "owner": "Fraud Investigation Team",
            "reason": "Initiate 30-45 day investigation & provisional credit eligibility check (within 10 working days).",
        })
        actions.append({
            "action": "Escalate to Senior Fraud Analyst",
            "priority": "High",
            "owner": "L2 Fraud Desk",
            "reason": f"Customer sentiment is '{sentiment}' with High risk classification.",
        })

    elif intent == "KYC":
        actions.append({
            "action": "Request / Verify OVD Documents (PAN, Aadhaar)",
            "priority": "Medium",
            "owner": "KYC Compliance Desk",
            "reason": "Ensure PMLA / RBI KYC compliance before lifting account restrictions.",
        })
        if any(w in text_lower for w in ("video", "vcip", "v-cip", "online", "blocked", "frozen")):
            actions.append({
                "action": "Trigger Video-KYC (V-CIP) Link",
                "priority": "High" if risk_level == "Medium" else "Medium",
                "owner": "Digital Onboarding System",
                "reason": "Fastest compliant path to re-activate restricted accounts.",
            })

    elif intent == "Loan":
        actions.append({
            "action": "Fetch Loan Application & CIBIL Status",
            "priority": "Medium",
            "owner": "Retail Lending Ops",
            "reason": "Provide exact processing SLA stage or sanction/disbursement update.",
        })
        if any(w in text_lower for w in ("foreclos", "prepay", "emi", "interest", "reject")):
            actions.append({
                "action": "Escalate to Loan Servicing Specialist",
                "priority": "Medium",
                "owner": "Lending Support",
                "reason": "Review interest rate band, foreclosure terms, or EMI schedule.",
            })

    else:  # Account Access / General
        actions.append({
            "action": "Send Secure Password / OTP Reset Link",
            "priority": "Medium" if risk_level == "Medium" else "Low",
            "owner": "Automated Identity Service",
            "reason": "Restore customer self-service access after identity verification.",
        })
        if any(w in text_lower for w in ("locked", "hacked", "compromised", "suspicious")):
            actions.append({
                "action": "Temporarily Lock Login & Escalate to Security",
                "priority": "High",
                "owner": "Account Security Team",
                "reason": "Potential account takeover indicator detected.",
            })

    if sentiment in {"Angry", "Frustrated", "Urgent"} and risk_level != "High":
        actions.append({
            "action": "Prioritize SLA Callback (< 2 Hours)",
            "priority": "Medium",
            "owner": "Customer Experience Desk",
            "reason": f"Customer emotional state detected as '{sentiment}'.",
        })

    return actions
