"""
Upload service module for SenseML.
Handles file parsing, validation, encoding detection, and basic dataset structural checks.
"""

import io
import os
import pandas as pd
from typing import Tuple, Optional


class UploadError(Exception):
    """Custom exception class for file upload and parsing errors."""
    pass


class UploadService:
    """Service to handle dataset uploading and validation."""

    @staticmethod
    def validate_file_extension(filename: str) -> str:
        """
        Validates the file extension and returns it.
        Raises UploadError if the extension is not supported.
        """
        _, ext = os.path.splitext(filename)
        ext = ext.lower()
        if ext not in {'.csv', '.xlsx'}:
            raise UploadError(
                f"Unsupported file format: {ext}. Only CSV and XLSX files are allowed."
            )
        return ext

    @classmethod
    def load_dataset(cls, file_content: bytes, filename: str) -> pd.DataFrame:
        """
        Parses raw bytes of the file, detects file format, handles encoding errors,
        validates content, and returns a Pandas DataFrame.
        """
        ext = cls.validate_file_extension(filename)
        
        if len(file_content) == 0:
            raise UploadError("The uploaded file is empty (0 bytes).")

        df = None

        if ext == '.csv':
            # Try parsing CSV with multiple encodings
            encodings = ['utf-8', 'latin1', 'cp1252', 'utf-16']
            for encoding in encodings:
                try:
                    df = pd.read_csv(io.BytesIO(file_content), encoding=encoding)
                    break  # Success
                except (UnicodeDecodeError, LookupError):
                    continue
                except Exception as e:
                    raise UploadError(f"Error reading CSV: {str(e)}")
            
            if df is None:
                raise UploadError(
                    "Unable to decode CSV file. Please verify the file encoding (UTF-8 recommended)."
                )

        elif ext == '.xlsx':
            try:
                # Read using openpyxl engine
                df = pd.read_excel(io.BytesIO(file_content), engine='openpyxl')
            except Exception as e:
                raise UploadError(f"Error reading Excel file: {str(e)}")

        # Post-load validation
        if df is None:
            raise UploadError("Failed to parse the dataset.")

        if df.empty:
            raise UploadError("The uploaded dataset contains no data (empty rows).")

        if len(df.columns) == 0:
            raise UploadError("The uploaded dataset contains no columns.")

        # Strip spaces from column names to avoid key errors later
        df.columns = [str(col).strip() for col in df.columns]

        return df
