import os
import sys
from dotenv import load_dotenv

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from config import Settings
from graph import build_graph
from IPython.display import Image

def main():
    load_dotenv()
    settings = Settings()
    
    # Build the compiled graph
    graph = build_graph(settings)
    
    # Get the graph image bytes (LangGraph natively supports Mermaid PNGs)
    png_bytes = graph.get_graph().draw_mermaid_png()
    
    # Save it to a file
    output_path = "graph_visualization.png"
    with open(output_path, "wb") as f:
        f.write(png_bytes)
        
    print(f"Graph successfully saved to: {output_path}")
    print("You can now open this image file to view your architecture!")

if __name__ == "__main__":
    main()
