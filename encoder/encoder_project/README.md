# Encoder QA

A Flask interface for the saved encoder question-answering model. Enter a question and a passage; the model extracts an answer span from that passage.

## Run

From this directory, install the dependencies and start the app:

```bash
python -m pip install -r requirements.txt
python main.py
```

Open <http://127.0.0.1:5000>. The app loads `qa_model.pt` and the local tokenizer files at startup, and runs on CPU or CUDA when available. Text entered into the form is processed in memory and is not stored.
