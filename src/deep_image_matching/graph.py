import logging
import math
import os
import sqlite3
from pathlib import Path
from typing import Union

import matplotlib
import networkx as nx
import numpy as np
from pyvis.network import Network

from deep_image_matching.utils.database import pair_id_to_image_ids

matplotlib.use("Agg")  # Use a non-interactive backend for matplotlib

logger = logging.getLogger("dim")

TEMPLATE_DIR = Path(__file__).parent / "utils" / "templates"


def save_output_graph(G: nx.Graph, path: Union[str, Path]) -> None:
    """Save a NetworkX graph as an HTML visualization using pyvis.

    Args:
        G: The NetworkX graph to visualize.
        path: The output filename/path for the HTML file.
    """
    nt = Network()

    # HTML template for view graph details panel
    template_path = TEMPLATE_DIR / "template.html"
    nt.set_template(str(template_path))
    print(f"Using template: {template_path}")
    nt.from_nx(G)
    nt.toggle_physics(False)

    # Get graph attributes with defaults
    edges = G.number_of_edges()
    aligned = G.graph.get("aligned_nodes", 0)
    not_aligned = G.graph.get("na_aligned_nodes", 0)
    communities = G.graph.get("communities", [])

    nt.set_options(
        f"""
    var options = {{
     "properties": {{
      "edges": {edges},
      "aligned": {aligned},
      "not_aligned": {not_aligned},
      "communities": {communities}
      }}
    }}
    """
    )
    html = nt.generate_html(str(path), notebook=False)
    with open(path, mode="w", encoding="utf-8") as fp:
        fp.write(html)


def build_top_edge_subgraph(G: nx.Graph, keep_ratio: float = 0.3) -> nx.Graph:
    """Return a copy of ``G`` that keeps only the strongest ``keep_ratio`` edges."""

    top_graph = nx.Graph()
    top_graph.add_nodes_from(G.nodes(data=True))

    if G.number_of_edges() and keep_ratio > 0:
        keep_ratio = min(max(keep_ratio, 0.0), 1.0)
        keep_count = max(1, int(math.ceil(G.number_of_edges() * keep_ratio)))
        sorted_edges = sorted(
            G.edges(data=True), key=lambda e: e[2].get("matches", 0), reverse=True
        )
        top_graph.add_edges_from(
            (u, v, data.copy()) for u, v, data in sorted_edges[:keep_count]
        )
    else:
        sorted_edges = []

    # Guarantee that every node with at least one neighbor in the original graph keeps a connection.
    for node in G.nodes():
        if G.degree(node) == 0 or top_graph.degree(node) > 0:
            continue
        # Pick the strongest edge incident to this node in the original graph.
        best_neighbor = max(
            G.neighbors(node),
            key=lambda nbr: G.edges[node, nbr].get("matches", 0),
            default=None,
        )
        if best_neighbor is None:
            continue
        edge_data = G.edges[node, best_neighbor].copy()
        top_graph.add_edge(node, best_neighbor, **edge_data)

    def find(parent, node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(parent, rank, a, b):
        root_a = find(parent, a)
        root_b = find(parent, b)
        if root_a == root_b:
            return False
        if rank[root_a] < rank[root_b]:
            parent[root_a] = root_b
        elif rank[root_a] > rank[root_b]:
            parent[root_b] = root_a
        else:
            parent[root_b] = root_a
            rank[root_a] += 1
        return True

    if top_graph.number_of_edges():
        parent = {node: node for node in top_graph.nodes()}
        rank = {node: 0 for node in top_graph.nodes()}
        for u, v in top_graph.edges():
            union(parent, rank, u, v)

        def is_connected():
            roots = {find(parent, node) for node in top_graph.nodes() if top_graph.degree(node) > 0}
            return len(roots) <= 1

        if not is_connected():
            if not sorted_edges:
                sorted_edges = sorted(
                    G.edges(data=True), key=lambda e: e[2].get("matches", 0), reverse=True
                )

            for u, v, data in sorted_edges:
                if u not in top_graph or v not in top_graph:
                    continue
                if top_graph.has_edge(u, v):
                    continue
                if union(parent, rank, u, v):
                    top_graph.add_edge(u, v, **data.copy())
                    if is_connected():
                        break

    for attr in ("aligned_nodes", "na_aligned_nodes", "communities"):
        if attr in G.graph:
            top_graph.graph[attr] = G.graph[attr]

    return top_graph


def view_graph(
    db: Union[str, Path], output_dir: Union[str, Path], imgs_dir: Union[str, Path]
) -> None:
    """Create graph visualizations from image matching database.

    This function creates interactive HTML visualizations of the image matching graph,
    including community detection, maximum spanning trees, and outlier identification.

    Args:
        db: Path to the SQLite database containing image matching results.
        output_dir: Directory where output files will be saved.
        imgs_dir: Directory containing the input images.
    """
    logger.info("Creating view graph visualization...")

    # Convert to Path objects
    db_path = Path(db)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Get current working directory and make imgs_path relative to it
    cwd = Path.cwd()
    imgs_path = Path(imgs_dir).resolve()

    # Calculate relative path from current working directory to images
    try:
        imgs_relative_to_cwd = imgs_path.relative_to(cwd)
    except ValueError:
        # If images are not under cwd, use absolute path
        imgs_relative_to_cwd = imgs_path

    con = sqlite3.connect(str(db_path))
    cur = con.cursor()

    # Add nodes with image preview capability
    G = nx.Graph()
    res = cur.execute("SELECT name, image_id from images")
    for name, img_id in res.fetchall():
        G.add_node(int(img_id), label=str(img_id), shape="circle", title=name)

    # Add edges
    res = cur.execute("SELECT pair_id, rows FROM two_view_geometries")
    for pair_id, rows in res.fetchall():
        img1, img2 = pair_id_to_image_ids(pair_id)
        img1 = int(img1)
        img2 = int(img2)
        G.add_edge(img1, img2, matches=rows)

    # Handle case where there are no edges
    if G.number_of_edges() == 0:
        logger.warning(
            "No edges found in the graph. Cannot proceed with visualization."
        )
        return

    # Create list of aligned images and add NA prefix for not aligned images
    aligned_nodes = []
    na_nodes = []
    for n in G.nodes():
        if G.degree[n] == 0:
            G.nodes[n]["aligned"] = 0
            na_nodes.append(n)
        else:
            aligned_nodes.append(n)
            G.nodes[n]["aligned"] = 1

    G.graph["aligned_nodes"] = len(aligned_nodes)
    G.graph["na_aligned_nodes"] = len(na_nodes)
    # Find min and max edge values for normalization
    edge_data = [data["matches"] for _, _, data in G.edges(data=True)]
    max_edge_value = max(edge_data)
    min_edge_value = min(edge_data)
    denom = max_edge_value - min_edge_value

    # Scale edge width and assign label to edge popup
    for edge in G.edges():
        matches = G.edges[edge]["matches"]
        normalized = ((matches - min_edge_value) + 1) / denom if denom else 1
        G.edges[edge]["weight"] = np.power(normalized, 2) * 10
        G.edges[edge]["title"] = matches
        G.edges[edge]["label"] = str(matches)

    # Compute node positions using the spring layout
    if aligned_nodes:
        AG = G.subgraph(aligned_nodes)
        pos_aligned = nx.spring_layout(
            AG, seed=0, weight="matches", iterations=50, scale=800
        )

        for n, pos in pos_aligned.items():
            G.nodes[n]["x"] = pos[0]
            G.nodes[n]["y"] = -pos[1]

        # Compute maximum spanning tree
        MST = nx.maximum_spanning_tree(AG, "matches")
        MST_raw = nx.maximum_spanning_tree(AG, "matches")
    else:
        MST = nx.Graph()
        MST_raw = nx.Graph()

    if na_nodes:
        NAG = G.subgraph(na_nodes)
        pos_na = nx.planar_layout(NAG, scale=100, center=[-800, -800], dim=2)
        for n, pos in pos_na.items():
            G.nodes[n]["x"] = pos[0]
            G.nodes[n]["y"] = -pos[1]

    # Remove output files if they exist
    files_to_remove = [
        output_dir / "raw_mst_pairs.txt",
        output_dir / "exp_mst_pairs.txt",
        output_dir / "communities.csv",
        output_dir / "communities.txt",
    ]
    for file_path in files_to_remove:
        if file_path.exists():
            file_path.unlink()

    G.graph["communities"] = []

    # Copy essential graph attributes to MST graphs
    MST.graph["aligned_nodes"] = G.graph["aligned_nodes"]
    MST.graph["na_aligned_nodes"] = G.graph["na_aligned_nodes"]
    MST.graph["communities"] = G.graph["communities"]

    MST_raw.graph["aligned_nodes"] = G.graph["aligned_nodes"]
    MST_raw.graph["na_aligned_nodes"] = G.graph["na_aligned_nodes"]
    MST_raw.graph["communities"] = G.graph["communities"]

    top_graph = build_top_edge_subgraph(G, keep_ratio=0.3)

    # Write MST and MST_expanded pairs output files
    raw_mst_file = output_dir / "raw_mst_pairs.txt"
    with open(raw_mst_file, "w", encoding="utf-8") as f:
        for e in MST_raw.edges():
            node1_name = G.nodes[e[0]]["title"]
            node2_name = G.nodes[e[1]]["title"]
            print(f"{node1_name} {node2_name}", file=f)

    exp_mst_file = output_dir / "exp_mst_pairs.txt"
    with open(exp_mst_file, "w", encoding="utf-8") as f:
        for e in MST.edges():
            node1_name = G.nodes[e[0]]["title"]
            node2_name = G.nodes[e[1]]["title"]
            print(f"{node1_name} {node2_name}", file=f)

    # Save graph visualizations
    try:
        cwd = os.getcwd()
        os.chdir(output_dir)
        save_output_graph(G, "graph.html")
        save_output_graph(MST, "exp_mst.html")
        save_output_graph(MST_raw, "raw_mst.html")
        save_output_graph(top_graph, "top30_graph.html")
    except Exception as e:
        logger.error(f"Error saving graph visualizations: {e}")
        return
    finally:
        os.chdir(cwd)

    logger.info(f"View graphs written at {output_dir}")
    con.close()
