"""Fit and freeze all decisions before any evaluation image is opened."""
import guard
from corpus import extract, DIGESTS
from ordering import train
import evaluation


def run():
    fit, thresholds = extract('fit')
    mat, offset, orders, info = train(fit)
    info.update(manifests=DIGESTS,reliability=thresholds)
    guard.save('frozen.json',info)
    evaluation.run(fit,thresholds,mat,offset,orders,info)


if __name__ == '__main__':
    run()
