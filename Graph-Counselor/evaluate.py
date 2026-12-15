"""Run Graph Counselor on the five node classification datasets."""
from common import BASE
from counselor import run
from model import Model


if __name__ == "__main__":
    work = BASE / "graph-counselor"
    work.mkdir(parents=True, exist_ok=True)
    run(Model(), work)
