"""Finish the report in Microsoft Word and write the PDF.

    py -3.10 report/export_pdf.py

Run after build_report.py. Needs Microsoft Word and pywin32 (Windows only).
- Table columns are fitted to their content and then to the page width.
- Captions stay with their tables, short tables stay on one page, and a long table keeps its
  header row with the first data row and its last rows together.
- Figures stay on the same page as their captions.
"""
import sys
from pathlib import Path

import win32com.client

REPORT = Path(__file__).resolve().parent
DOCX = REPORT / "Gencer_YZM5110_Practical_Project.docx"
PDF = REPORT / "Gencer_YZM5110_Practical_Project.pdf"
KEEP_TOGETHER_MAX_ROWS = 16
WD_PARAGRAPH, WD_AUTOFIT_CONTENT, WD_AUTOFIT_WINDOW, WD_EXPORT_PDF, WD_PAGES = 4, 1, 2, 17, 2


def main():
    if list(REPORT.glob("~$*")):
        sys.exit("The report seems to be open in Word; close it first.")
    word = win32com.client.DispatchEx("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    try:
        doc = word.Documents.Open(str(DOCX))
        for i in range(1, doc.Tables.Count + 1):
            table = doc.Tables(i)
            rows = table.Rows.Count
            table.AllowAutoFit = True
            table.AutoFitBehavior(WD_AUTOFIT_CONTENT)
            table.AutoFitBehavior(WD_AUTOFIT_WINDOW)
            table.Rows(1).HeadingFormat = True
            table.Rows.AllowBreakAcrossPages = False
            caption = table.Range.Previous(WD_PARAGRAPH, 1)
            if caption is not None:
                caption.ParagraphFormat.KeepWithNext = True
            together = range(1, rows) if rows <= KEEP_TOGETHER_MAX_ROWS else (1, rows - 2, rows - 1)
            for r in together:
                table.Rows(r).Range.ParagraphFormat.KeepWithNext = True
        for i in range(1, doc.InlineShapes.Count + 1):
            doc.InlineShapes(i).Range.Paragraphs(1).Format.KeepWithNext = True
        doc.Save()
        pages = doc.ComputeStatistics(WD_PAGES)
        # PDF, print quality, whole document, document properties, heading bookmarks, structure tags, fonts
        doc.ExportAsFixedFormat(str(PDF), WD_EXPORT_PDF, False, 0, 0, 1, 1, 0, True, True, 1, True, True, False)
        doc.Close(0)
        print(f"PDF written to {PDF} ({pages} pages)")
    finally:
        word.Quit()


if __name__ == "__main__":
    main()
