import json
import os
from pathlib import Path
import streamlit as st
from ui.report import render_scientific_report
payload = Path(os.environ['COSIN_REPORT_TEST_PAYLOAD'])
render_scientific_report(json.loads(payload.read_text(encoding='utf-8')))
