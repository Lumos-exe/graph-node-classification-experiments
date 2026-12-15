"""Standalone entry for the server's graph classification methods."""
import argparse
from common import BASE, NAMES

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('method', choices=['graph-counselor', 'hipporag2', 'routerag', 'openie'])
    method = parser.parse_args().method
    BASE.mkdir(exist_ok=True)
    work = BASE / method
    work.mkdir(exist_ok=True)
    if method == 'openie':
        from shared_openie import METHODS, POOL, init_pool, run
        for target in METHODS:
            (BASE / target).mkdir(exist_ok=True)
        (BASE / 'openie-helper').mkdir(exist_ok=True)
        if not (POOL / 'manifest.json').exists():
            init_pool(96)
        run('openie-helper')
        return
    if method != 'graph-counselor':
        if not (BASE/'openie-helper/openie_complete.json').is_file():
            raise SystemExit('Run ./run.sh openie first.')
        for name in NAMES:
            assert (work/name/'openie_cache.json').samefile(BASE/'shared-openie'/(name+'.json'))
    from model import Model
    model = Model()
    if method == 'graph-counselor':
        from counselor import run
        run(model, work)
    else:
        from retrieval import finish
        finish(model, work, method)

if __name__ == '__main__':
    main()
