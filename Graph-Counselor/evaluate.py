"""Run Graph Counselor on the five node classification datasets."""
from common import BASE
from counselor import run
from model import Model


if __name__ == "__main__":
    work = BASE / "graph-counselor"
    work.mkdir(parents=True, exist_ok=True)
    protocol = work / "node-prompts.json"
    from agent import PROMPTS
    from common import read, write
    if protocol.exists():
        if read(protocol) != PROMPTS:
            raise ValueError("Use a fresh output directory for changed prompts")
    elif (work / "records.sqlite").exists():
        raise ValueError("Archive existing predictions before changing prompts")
    else:
        write(protocol, PROMPTS)
    run(Model(), work)
