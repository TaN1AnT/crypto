import subprocess, sys

def run():
    code = subprocess.call([sys.executable, "-m", "src.train"])
    if code != 0:
        raise SystemExit(code)

if __name__ == "__main__":
    run()
