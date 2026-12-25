'''
Quick check of the training pipeline: one model, one task, few epochs.

Run from inside code/:
    python test_train.py /path/to/ptb-xl-...-1.0.3/ /path/to/output/ [epochs]
'''
import os
import sys
import time

from experiments.scp_experiment import SCP_Experiment


def main(datafolder, outputfolder, epochs):
    # the pipeline concatenates paths as strings, so both need a trailing slash
    datafolder = datafolder.rstrip('/') + '/'
    outputfolder = outputfolder.rstrip('/') + '/'

    name = 'mini_superdiag'
    modelname = 'fastai_resnet1d_wang_ep' + str(epochs)
    conf = {'modelname': modelname, 'modeltype': 'fastai_model', 'parameters': dict(epochs=epochs)}

    e = SCP_Experiment(name, 'superdiagnostic', datafolder, outputfolder, [conf])

    start = time.perf_counter()
    e.prepare()
    print('prepare: %.0f s' % (time.perf_counter() - start))

    start = time.perf_counter()
    e.perform()
    print('train + predict: %.0f s' % (time.perf_counter() - start))

    e.evaluate(n_bootstraping_samples=100, n_jobs=2, bootstrap_eval=True, dumped_bootstraps=False)

    for m in ['naive', modelname]:
        path = os.path.join(outputfolder, name, 'models', m, 'results', 'te_results.csv')
        print('\n' + m)
        with open(path) as f:
            print(f.read())


if __name__ == '__main__':
    if len(sys.argv) not in (3, 4):
        sys.exit('Usage: python test_train.py /path/to/ptbxl/ /path/to/output/ [epochs]')
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) == 4 else 5)
