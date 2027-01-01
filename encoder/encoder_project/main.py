from flask import Flask, render_template, request

from model import QA_SYSTEM, answer_question

app = Flask(__name__)


@app.route("/", methods=["GET", "POST"])
def home():
    question = ""
    context = ""
    answer = None
    error = None

    if request.method == "POST":
        question = request.form.get("question", "").strip()
        context = request.form.get("context", "").strip()
        try:
            answer = answer_question(QA_SYSTEM, question, context)
        except ValueError as exc:
            error = str(exc)

    return render_template(
        "index.html",
        question=question,
        context=context,
        answer=answer,
        error=error,
    ), (400 if error else 200)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
