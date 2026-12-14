# AI Document Assistant

A beginner-friendly Streamlit RAG application. Upload documents or load publicly shared Google Drive files, then ask questions using hybrid retrieval and the Groq API.

## Features

- Upload PDF, DOCX, TXT and Markdown (`.md`) files.
- Load supported files from a public Google Drive file or folder link.
- Extract text and show document information and a preview.
- Preserve PDF page numbers. DOCX, TXT and MD page numbers are shown as unavailable because their page layout is not reliably represented by extracted text.
- Split text into overlapping chunks and retain filename/page metadata.
- Generate Sentence Transformers embeddings.
- Use FAISS for semantic search and keyword matching for hybrid retrieval.
- Send retrieved chunks to Groq and ask it to answer only from the supplied context.
- Display retrieved source chunks below every answer.
- Cache the embedding model and embedding results; retain processed documents and vectors in Streamlit session state.

## Project files

```text
AI-Document-Assistant/
├── app.py
├── requirements.txt
└── README.md
```

## 1. Requirements

- Python 3.10 or newer (Python 3.11 is a good choice).
- A Groq API key.
- Internet access for downloading the embedding model and accessing Groq.
- Google Drive files/folders must be shared so that anyone with the link can view/download them. Private Drive files requiring Google sign-in are not supported by this simple version.

## 2. Install and run locally

Open a terminal in the project folder:

```bash
python -m venv venv
```

Activate the environment on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a folder named `.streamlit` in the project folder. Inside it, create `secrets.toml`:

```toml
GROQ_API_KEY = "paste_your_own_groq_api_key_here"
```

Do not share this file or commit it to GitHub. Add `.streamlit/secrets.toml` to `.gitignore` if you create one.

Run the application:

```bash
streamlit run app.py
```

## 3. Deploy on Streamlit Community Cloud

1. Push `app.py`, `requirements.txt` and `README.md` to a GitHub repository.
2. Create or open the app in Streamlit Community Cloud.
3. Open the app's **Settings → Secrets** section.
4. Add the following secret:

```toml
GROQ_API_KEY = "your_groq_api_key"
```

5. Save and redeploy the app.

Never put the actual API key in `app.py`, `README.md`, or a public GitHub repository.

## 4. How the application works

1. **Document input:** The user uploads files or provides a public Google Drive link.
2. **Text extraction:** A separate extraction function handles each supported file format.
3. **Chunking:** Extracted text is divided into 1,000-character chunks with 150-character overlap.
4. **Embeddings:** Sentence Transformers converts each chunk into a numerical vector. Cached results are reused for identical text and model inputs.
5. **FAISS:** Normalized vectors are stored in a FAISS inner-product index, which performs cosine-similarity search.
6. **Keyword search:** Important words in the question are matched against each chunk.
7. **Hybrid search:** Semantic and keyword scores are combined (70% semantic + 30% keyword).
8. **Groq:** The question and retrieved chunks are sent to the selected Groq model. The prompt tells the model to use only the provided context.
9. **Sources:** The app displays the retrieved text, filename and page number when available.

## 5. Important notes and limitations

- The first run downloads the Sentence Transformers model, so startup may take time and require internet access.
- Embeddings are cached and kept in Streamlit session state. Session state is session-specific; restarting the app or starting a new session may require processing documents again.
- The current version keeps document vectors in memory. It does not provide permanent disk-based storage.
- Google Drive folder downloads work only when Drive permissions allow access without signing in. Very large folders may exceed available memory or hosting limits.
- Scanned/image-only PDFs need OCR. This version extracts selectable PDF text and does not include OCR.
- PDF page numbers are preserved. DOCX, TXT and MD page numbers are not reliably available from text extraction.
- Hybrid search is a simple baseline, not a guarantee that every relevant passage will be retrieved. Review the source chunks when checking an answer.
- The Groq model ID can be changed in the sidebar if the default model is unavailable to your account.
- Do not upload confidential documents to a hosted app unless you have permission and understand the service's data handling.

## 6. Troubleshooting

**`GROQ_API_KEY` missing**

Check that `.streamlit/secrets.toml` exists locally, or that the secret is configured in Streamlit Cloud.

**Google Drive download fails**

Check that the link is correct and that the file/folder is shared with "Anyone with the link" as a viewer. Private files requiring Google authentication are not supported here.

**No text extracted from a PDF**

The PDF may contain scanned images rather than selectable text. OCR support would need to be added separately.

**Installation problems with FAISS**

Use a supported Python version (such as Python 3.11) and reinstall the packages in a fresh virtual environment.

---

Built with Python, Streamlit, Sentence Transformers, FAISS and Groq.
