# This is a sample Python script.
import os

os.environ["OMP_NUM_THREADS"] = '1'

import argparse
import torch

from configure import get_default_config
from utils import set_seed
from runmodule import RunModule

# Press Shift+F10 to execute it or replace it with your code.
# Press Double Shift to search everywhere for classes, files, tool windows, actions, and settings.

dataset = {
    0: "Caltech101-20",
    1: "Scene_15",
    2: "HandWritten",
    3: "Caltech101_7",
    4: "Caltech101",
    5: "WebKB",
    6: "prokaryotic",
    7: "Reuters_dim10"  # this is doing
}

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', type=int, default='2', help='dataset id')
parser.add_argument('--devices', type=str, default='0', help='gpu device ids')
parser.add_argument('--print_num', type=int, default='50', help='gap of print evaluations')

args = parser.parse_args()
dataset = dataset[args.dataset]


def main():
    # Environments
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.devices)
    use_cuda = torch.cuda.is_available()
    device = torch.device('cuda:0' if use_cuda else 'cpu')

    # get configure and logger
    config = get_default_config(dataset)
    config['print_num'] = args.print_num
    config['Dataset']["name"] = dataset

    # set seed
    set_seed(config['training']['seed'])

    run = RunModule(config, device)
    # run.pretrain_ae()
    # for run.cfg['training']['lambda3'] in [0.01, 0.1, 1, 10, 50]:
    #     for run.cfg['training']['furthest'] in [0.02, 0.024, 0.026, 0.028, 0.03, 0.032, 0.034, 0.038, 0.4]:
    #         print("lambda3 = {}, furthest = {}".format(str(run.cfg['training']['lambda3']), str(run.cfg['training']['furthest'])))
    #         run.pretrain_ae()
    # run.get_coefficient()
    # run.train()
    for run.cfg['training']['weight_se'] in [0.001, 0.01, 0.1, 1, 10, 100, 1000, 2000, 5000, 10000]:
        run.get_coefficient()
    # # run.train()
    # # run.test_Hand()
    # # for run.cfg['training']['knn_exp'] in [120, 140, 160, 200, 220, 240]:
        for run.cfg['training']['lambda4'] in [0.01, 0.1, 1, 10, 20, 50, 100, 200, 500, 1000]:
            print("weight_se = {}, knn_exp = {}, lambda4 = {}".format(str(run.cfg['training']['weight_se']),
                                                                      str(run.cfg['training']['knn_exp']),
                                                                      str(run.cfg['training']['lambda4'])))
            run.train()
    # run.get_umap()


# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    main()

# See PyCharm help at https://www.jetbrains.com/help/pycharm/
