from __future__ import annotations

import networkx as nx
import plotly.graph_objects as go

CAUSAL_CHAINS = {
    "Congestion": ["Traffic Load", "PRB Utilization", "Queue Delay", "Latency", "Throughput Drop"],
    "RF Interference": ["RF Interference", "SINR Drop", "Retransmissions", "Throughput Drop", "Handover Failures"],
    "Backhaul Bottleneck": ["Backhaul Saturation", "Latency Spike", "Multi-cell Throughput Drop"],
    "Mobility / Load-Balancing Issue": ["Load Imbalance", "Handover Offset Mismatch", "Handover Failures", "Cell Edge Degradation"],
}


def build_causal_graph(diagnosis: str) -> nx.DiGraph:
    chain = CAUSAL_CHAINS.get(diagnosis, [])
    graph = nx.DiGraph()
    for i in range(len(chain) - 1):
        graph.add_edge(chain[i], chain[i + 1])
    return graph


def plot_causal_graph(graph: nx.DiGraph) -> go.Figure:
    if graph.number_of_nodes() == 0:
        return go.Figure(layout=go.Layout(title="No evidence causal graph available"))

    try:
        nodes = list(nx.topological_sort(graph))
    except Exception:
        nodes = list(graph.nodes())
    pos = {node: (i, 0) for i, node in enumerate(nodes)}

    edge_x, edge_y = [], []
    for u, v in graph.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x += [x0, x1, None]
        edge_y += [y0, y1, None]

    node_x = [pos[n][0] for n in nodes]
    node_y = [pos[n][1] for n in nodes]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=edge_x, y=edge_y, mode="lines", line=dict(width=3), hoverinfo="none"))
    fig.add_trace(go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        text=nodes,
        textposition="top center",
        marker=dict(size=28, line=dict(width=2)),
        hoverinfo="text",
    ))
    fig.update_layout(
        title="Evidence Causal Graph  (left to right = temporal propagation order)",
        showlegend=False,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        margin=dict(l=20, r=20, t=60, b=40),
        height=330,
    )
    return fig