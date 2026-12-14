"""Print the compiled LangGraph Mermaid diagram."""

from __future__ import annotations

from talent_scout.graph import build_graph


def main() -> None:
    app = build_graph()
    print(app.get_graph().draw_mermaid())


if __name__ == "__main__":
    main()
