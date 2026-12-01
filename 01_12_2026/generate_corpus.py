"""Generate a reproducible fictional company knowledge corpus for the exercise."""
from __future__ import annotations

import csv
from pathlib import Path

import pymupdf
from docx import Document

ROOT = Path(__file__).parent / "data"
DEPARTMENTS = ["People", "Finance", "Security", "Engineering", "Customer Success", "Legal", "Sales", "Operations", "Product", "Facilities", "Procurement", "Data"]
KINDS = ["handbook", "standard", "procedure", "guide", "policy", "playbook", "reference", "checklist", "framework", "protocol", "directory", "catalog"]


def section_words(dept: str, kind: str, number: int, part: int, count: int = 128) -> str:
    base = (f"YOHO {dept} {kind} {number} section {part} "
            "company team employees managers process records approval controls "
            "business service customer responsible review effective requirements "
            "secure accurate complete documented owner timeline support "
            "request outcome evidence guidance standard exception escalation "
            "training access retention quality improvement risk communication "
            "resource planning operations decision notice coordination "
            "measurement audit response resolution governance accountability "
            "workflow implementation monitoring quarterly annual department "
            "information equipment supplier contract budget change incident "
            "objective scope eligibility procedure deliverable milestone "
            "consultation authorization reporting continuity performance "
            "confidentiality transparency fairness accessibility reliability "
            "recordkeeping assessment corrective action followup confirmation "
            "stakeholder approval published version updated current applicable "
            "business days contact channel form repository policy owner "
            "review cycle exception request evidence manager notice completion "
            "service level controls resources responsibilities definitions")
    words = base.split()
    return " ".join((words * ((count + len(words) - 1) // len(words)))[:count])


def write_pdf(path: Path, dept: str, kind: str, n: int, pages: int) -> None:
    doc = pymupdf.open()
    for page_no in range(pages):
        page = doc.new_page()
        page.insert_text((45, 42), f"YOHO {dept} {kind.title()} {n} | Page {page_no + 1}", fontsize=11)
        page.insert_textbox(pymupdf.Rect(45, 60, 550, 790), section_words(dept, kind, n, page_no + 1), fontsize=8, lineheight=1.35)
    doc.save(path)
    doc.close()


def write_docx(path: Path, dept: str, kind: str, n: int, sections: int) -> None:
    doc = Document()
    doc.add_heading(f"YOHO {dept} {kind.title()} {n}", 0)
    for part in range(1, sections + 1):
        doc.add_heading(f"Section {part}", 1)
        doc.add_paragraph(section_words(dept, kind, n, part))
    doc.save(path)


def write_csv(path: Path, dept: str, kind: str, n: int, rows: int) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["record_id", "department", "topic", "content"])
        writer.writeheader()
        for row in range(1, rows + 1):
            writer.writerow({"record_id": f"{dept[:2].upper()}-{n:02d}-{row:02d}", "department": dept,
                             "topic": f"{kind.title()} {row}", "content": section_words(dept, kind, n, row, 128)})


def main() -> None:
    pdf_dir, docx_dir, csv_dir = (ROOT / x for x in ("pdf", "word", "csv"))
    for directory in (pdf_dir, docx_dir, csv_dir):
        directory.mkdir(parents=True, exist_ok=True)
    entries: list[tuple[str, str, str]] = []
    # Forty narrative documents: four have 13 page/paragraph chunks; the rest have 12.
    for i in range(1, 25):
        dept, kind = DEPARTMENTS[(i - 1) % len(DEPARTMENTS)], KINDS[(i - 1) % len(KINDS)]
        pages = 13 if i <= 4 else 12
        path = pdf_dir / f"{i:02d}_{dept.lower().replace(' ', '-')}_{kind}.pdf"
        write_pdf(path, dept, kind, i, pages)
        entries.append((path.relative_to(Path(__file__).parent).as_posix(), "PDF", f"Generated fictional YOHO {dept} {kind} document with {pages} pages."))
    for i in range(25, 41):
        j = i - 24
        dept, kind = DEPARTMENTS[(i - 1) % len(DEPARTMENTS)], KINDS[(i - 1) % len(KINDS)]
        path = docx_dir / f"{i:02d}_{dept.lower().replace(' ', '-')}_{kind}.docx"
        write_docx(path, dept, kind, i, 12)
        entries.append((path.relative_to(Path(__file__).parent).as_posix(), "Word", f"Generated fictional YOHO {dept} {kind} document with 12 sections."))
    # Twelve row-oriented CSV documents, each row is indexed as one text chunk.
    for i in range(41, 53):
        dept, kind = DEPARTMENTS[(i - 1) % len(DEPARTMENTS)], KINDS[(i - 1) % len(KINDS)]
        path = csv_dir / f"{i:02d}_{dept.lower().replace(' ', '-')}_{kind}_records.csv"
        write_csv(path, dept, kind, i, 13)
        entries.append((path.relative_to(Path(__file__).parent).as_posix(), "CSV", f"Generated fictional YOHO {dept} {kind} table; 13 records, indexed one row per text chunk."))
    lines = ["# Corpus sources", "", "This 52-file corpus contains fictional YOHO company policies and operational reference material generated locally for the corpus and indexing exercise. It does not describe a real company or contain external source documents.", "", "| File | Format | Source / notes |", "|---|---|---|"]
    for name, fmt, note in entries:
        lines.append(f"| [`{name}`]({name}) | {fmt} | {note} |")
    (Path(__file__).parent / "sources.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Generated {len(entries)} documents and sources.md")


if __name__ == "__main__":
    main()
