"""Compare Docling vs. LangChain's PyPDFLoader on an OCR / scanned document."""
from docling.document_converter import DocumentConverter
from langchain_text_splitters import MarkdownHeaderTextSplitter
from langchain_community.document_loaders import PyPDFLoader
import os


def parse_with_docling(pdf_path):
    """Parse a document with Docling, split by markdown headers, and print the sections."""
    try:
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"File not found: {pdf_path}")

        converter = DocumentConverter()
        markdown_document = converter.convert(pdf_path).document.export_to_markdown()

        headers_to_split_on = [
            ("#", "Header 1"),
            ("##", "Header 2"),
            ("###", "Header 3"),
        ]
        markdown_splitter = MarkdownHeaderTextSplitter(headers_to_split_on=headers_to_split_on)
        docs_list = markdown_splitter.split_text(markdown_document)

        print("\n✅ Full Extracted Content (Docling):")
        for idx, doc in enumerate(docs_list):
            print(f"\n🔹 Section {idx + 1}:\n{doc}\n" + "-" * 80)

        return docs_list

    except Exception as e:
        print(f"\n❌ Error during Docling processing: {e}")
        return []


def parse_with_langchain(pdf_path):
    """Parse a PDF with LangChain's PyPDFLoader and print the extracted text."""
    try:
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"File not found: {pdf_path}")

        loader = PyPDFLoader(pdf_path)
        pages = loader.load()
        text = "\n\n".join([page.page_content for page in pages])

        print("\n✅ Full Extracted Content (LangChain):\n")
        print(text)
        print("\n" + "=" * 100)

        return text

    except Exception as e:
        print(f"\n❌ Error during LangChain processing: {e}")
        return ""


def main():
    ocr_path = "test/ocr_test.pdf"
    scanned_pdf_path = "test/sample.png"  # PyPDFLoader can't read images, so expect it to fail here (that's the point of the comparison)

    print("\n🔍 Running Docling Extraction for OCR...")
    parse_with_docling(ocr_path)

    print("\n🔍 Running LangChain Extraction for OCR...")
    parse_with_langchain(ocr_path)

    print("\n🔍 Running Docling Extraction for scanned document...")
    parse_with_docling(scanned_pdf_path)

    print("\n🔍 Running LangChain Extraction for scanned document...")
    parse_with_langchain(scanned_pdf_path)


if __name__ == "__main__":
    main()
