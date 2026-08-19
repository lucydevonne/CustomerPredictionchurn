import plotly.graph_objects as go

# Create a gauge chart
def create_gauge_chart(probability):
    # Determine color based on churn probability
    if probability < 0.3:
        color = "#2f9e6f"
    elif probability < 0.6:
        color = "#d69e2e"
    else:
        color = "#d75a4a"

    # Create a gauge chart
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            domain={"x": [0, 1], "y": [0, 1]},
            title={"text": "Churn probability", "font": {"size": 20, "color": "#17201d"}},
            number={"suffix": "%", "font": {"size": 38, "color": "#17201d"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#87918d"},
                "bar": {"color": color},
                "bgcolor": "rgba(0,0,0,0)",
                "borderwidth": 2,
                "bordercolor": "#dfe5df",
                "steps": [
                    {"range": [0, 30], "color": "#e4f3eb"},
                    {"range": [30, 60], "color": "#f8efcf"},
                    {"range": [60, 100], "color": "#f8dfdc"},
                ],
                "threshold": {
                    "line": {"color": "#17201d", "width": 3},
                    "thickness": 0.75,
                    "value": 100
                }
            }
        )
    )

    # Update chart layout
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#17201d"},
        width=400,
        height=300,
        margin=dict(l=20, r=20, t=50, b=20)
    )

    return fig

# Create a model probability bar chart
def create_model_probability_chart(probabilities):
    models = list(probabilities.keys())
    probs = list(probabilities.values())

    fig = go.Figure(data=[
        go.Bar(
            x=probs,
            y=models,
            orientation='h',
            text=[f"{p:.1%}" for p in probs],
            textposition='auto',
            marker_color="#176b52"
        )
    ])

    # Update chart layout
    fig.update_layout(
        title="Churn probability by model",
        yaxis_title="Models",
        xaxis_title="Probability",
        xaxis=dict(tickformat=".0%", range=[0, 1]),
        height=400,
        margin=dict(l=20, r=20, t=50, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#17201d")
    )

    return fig
