import dash
from dash import html, dcc

app = dash.Dash(
    __name__,
    use_pages=True,
    suppress_callback_exceptions=True,
    title="ML + Dash (Heart)"
)

app.layout = html.Div([
    html.Header([
        html.H1("Heart ML Dashboard"),
    ], className="header"),

    html.Main([
        dash.page_container
    ], className="content"),
])

server = app.server

if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=8050)
