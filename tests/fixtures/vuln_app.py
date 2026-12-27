import hashlib
import sqlite3
import subprocess
from flask import Flask, request

app = Flask(__name__)

SECRET_KEY = "sk-live-prod-9988776655"

@app.route("/user")
def get_user():
    user = request.args.get("username", "")
    conn = sqlite3.connect("users.db")
    query = f"SELECT id, email FROM users WHERE username = '{user}'"
    row = conn.execute(query).fetchone()
    conn.close()
    return {"user": row}

def hash_password(pw: str) -> str:
    return hashlib.md5(pw.encode()).hexdigest()

@app.route("/ping")
def ping_host():
    host = request.args.get("host", "127.0.0.1")
    cmd = f"ping -c 1 {host}"
    out = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return {"stdout": out.stdout}

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
