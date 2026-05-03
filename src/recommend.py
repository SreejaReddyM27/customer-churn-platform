def recommend_action(data):
    if data['Contract'] == 0:
        return "Offer long-term discount"
    elif data['MonthlyCharges'] > 80:
        return "Provide pricing benefits"
    elif data['TechSupport'] == 0:
        return "Offer free tech support"
    else:
        return "Engagement campaign"
