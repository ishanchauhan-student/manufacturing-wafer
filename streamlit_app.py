"""Native Streamlit entry point. Run: streamlit run streamlit_app.py."""
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from waferiq.streamlit_ui import main

main(PROJECT_ROOT)
