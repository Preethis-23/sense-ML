"""
Download Service for SenseML.
Generates downloadable artefacts: pickled models/pipelines, reports, and predictions.
"""

import io
import pickle
import pandas as pd
from typing import Any, Optional


class DownloadService:
    """Produces downloadable byte streams for various SenseML artefacts."""

    @staticmethod
    def pickle_object(obj: Any) -> bytes:
        """Serialises any Python object to pickle bytes."""
        buffer = io.BytesIO()
        pickle.dump(obj, buffer)
        buffer.seek(0)
        return buffer.read()

    @staticmethod
    def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
        """Converts a DataFrame to CSV bytes (UTF-8)."""
        return df.to_csv(index=False).encode('utf-8')

    @staticmethod
    def text_to_bytes(text: str) -> bytes:
        """Converts text to UTF-8 bytes."""
        return text.encode('utf-8')

    @classmethod
    def generate_quality_report_html(
        cls,
        quality: dict,
        profile: dict,
        filename: str,
    ) -> str:
        """Generates a simple HTML quality report."""
        html = []
        html.append("<!DOCTYPE html><html><head>")
        html.append("<meta charset='utf-8'>")
        html.append("<title>SenseML - Data Quality Report</title>")
        html.append("<style>")
        html.append("body{font-family:'Inter',sans-serif;background:#020617;color:#F8FAFC;padding:2rem;}")
        html.append("h1{color:#0D9488;} h2{color:#38BDF8;} table{border-collapse:collapse;width:100%;margin:1rem 0;}")
        html.append("th,td{border:1px solid #1E293B;padding:8px 12px;text-align:left;}")
        html.append("th{background:#0F172A;} .score{font-size:2rem;font-weight:bold;color:#0D9488;}")
        html.append("</style></head><body>")

        html.append(f"<h1>SenseML Data Quality Report</h1>")
        html.append(f"<p>Dataset: <strong>{filename}</strong></p>")
        html.append(f"<p>Rows: {profile['dimensions']['rows']:,} | Columns: {profile['dimensions']['columns']}</p>")
        html.append(f"<p class='score'>Quality Score: {quality['quality_score']}/100</p>")

        # Issues table
        if quality['issues']:
            html.append("<h2>Detected Issues</h2>")
            html.append("<table><tr><th>Type</th><th>Column</th><th>Severity</th><th>Description</th><th>Recommendation</th></tr>")
            for iss in quality['issues']:
                html.append(f"<tr><td>{iss['type']}</td><td>{iss['column']}</td><td>{iss['severity']}</td>"
                            f"<td>{iss['description']}</td><td>{iss['recommendation']}</td></tr>")
            html.append("</table>")

        html.append("</body></html>")
        return "\n".join(html)

    @classmethod
    def generate_evaluation_report_html(
        cls,
        training_results: dict,
        task_type: str,
        filename: str,
    ) -> str:
        """Generates an HTML evaluation report for model training results."""
        html = []
        html.append("<!DOCTYPE html><html><head>")
        html.append("<meta charset='utf-8'>")
        html.append("<title>SenseML - Model Evaluation Report</title>")
        html.append("<style>")
        html.append("body{font-family:'Inter',sans-serif;background:#020617;color:#F8FAFC;padding:2rem;}")
        html.append("h1{color:#0D9488;} h2{color:#38BDF8;} table{border-collapse:collapse;width:100%;margin:1rem 0;}")
        html.append("th,td{border:1px solid #1E293B;padding:8px 12px;text-align:left;}")
        html.append("th{background:#0F172A;} .best{color:#0D9488;font-weight:bold;}")
        html.append("</style></head><body>")

        html.append(f"<h1>SenseML Model Evaluation Report</h1>")
        html.append(f"<p>Dataset: <strong>{filename}</strong></p>")
        html.append(f"<p>Task: <strong>{task_type.title()}</strong></p>")
        html.append(f"<p>Best Model: <strong class='best'>{training_results.get('best_model', 'N/A')}</strong></p>")

        # Leaderboard table
        html.append("<h2>Model Leaderboard</h2>")
        leaderboard = training_results.get('leaderboard', [])
        if leaderboard:
            # Get metric keys from first successful model
            first_ok = next((m for m in leaderboard if m['status'] == 'success'), None)
            if first_ok:
                metric_keys = [k for k in first_ok['metrics'].keys()
                               if k not in ('confusion_matrix', 'cv_mean', 'cv_std', 'training_time')]
                header_row = "<tr><th>Model</th>" + "".join(f"<th>{k.upper()}</th>" for k in metric_keys) + "<th>Time (s)</th></tr>"
                html.append(f"<table>{header_row}")
                for m in leaderboard:
                    if m['status'] != 'success':
                        continue
                    cls_attr = " class='best'" if m['model'] == training_results.get('best_model') else ""
                    cells = f"<td{cls_attr}>{m['model']}</td>"
                    for k in metric_keys:
                        val = m['metrics'].get(k, 'N/A')
                        cells += f"<td>{val}</td>"
                    cells += f"<td>{m['metrics'].get('training_time', 'N/A')}</td>"
                    html.append(f"<tr>{cells}</tr>")
                html.append("</table>")

        html.append("</body></html>")
        return "\n".join(html)
