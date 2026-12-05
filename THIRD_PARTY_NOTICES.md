# Third-party notices

**LogHub-2k** — https://github.com/logpai/loghub (also mirrored in https://github.com/logpai/logparser/tree/main/data/loghub_2k). Used through `training/prepare_dataset.py`, which downloads the official
structured and template CSVs (Apache, Linux, OpenSSH, HDFS) to `data/raw/loghub/`. The datasets are provided for research and academic use; cite the LogHub papers listed in the repository
when using results. Raw LogHub files and the records derived from them (`real_logs.csv`, `combined_logs.csv`, `independent_test_logs.csv`) are **not redistributed** in this repository.
`data/labels/template_mapping.csv` contains LogHub event templates and one to three example lines per template (IPs and e-mail addresses masked) so that you can review them; remove it if you cannot share LogHub-derived text.

**Reference project (architecture only, nothing copied):** codebasics/project-nlp-log-classification and its tutorial https://www.youtube.com/watch?v=Ji3_VX80YJg. Its code has no license file and its dataset has usage restrictions.
The video transcript was not accessible when this project was built.

**Libraries (PyPI, own licenses):** FastAPI, Uvicorn, Pydantic, pandas, NumPy, scikit-learn, joblib, pypdf, ChromaDB, rank-bm25, LangChain (core, text-splitters), LangGraph, Groq SDK, httpx, PyTorch, sentence-transformers; pytest and ruff for development.
**Pretrained model (downloaded by the user, not bundled):** sentence-transformers/all-MiniLM-L6-v2 (Apache-2.0). **Service:** Groq API (optional, user-supplied key, Groq terms apply).
Sample runbooks, incidents, templates and logs were written for this project. Parts of the code were written with AI assistance (Claude).
