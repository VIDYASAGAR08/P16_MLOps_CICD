from flask import Flask

app = Flask(__name__)

@app.route("/")
def home():

    return "MLOps CI/CD Pipeline Running Successfully"

@app.route("/health")
def health():

    return {
        "status":"Running",
        "service":"Loan Approval API"
    }

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5001
    )