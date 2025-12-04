import os
import random
import sys

import numpy as np
import scipy.io as sio
from scipy import sparse

import torch
from torch.utils.data.sampler import SequentialSampler, RandomSampler

import utils


def load_data(config):
    """Load data """
    dataset_info = config['Dataset']
    data_name = dataset_info["name"]
    main_dir = sys.path[0]
    X_list = []
    Y_list = []

    if data_name in ['Scene_15']:
        mat = sio.loadmat(os.path.join(main_dir, 'data', 'Scene-15.mat'))
        X = mat['X'][0]
        X_list.append(utils.normalize_row(X[0]).astype('float32'))
        X_list.append(utils.normalize_row(X[1]).astype('float32'))
        Y_list.append(np.squeeze(mat['Y']))

    elif data_name in ['LandUse-21']:
        mat = sio.loadmat(os.path.join(main_dir, 'data', 'LandUse-21.mat'))
        train_x = [sparse.csr_matrix(mat['X'][0, 0]).A, sparse.csr_matrix(mat['X'][0, 1]).A,
                   sparse.csr_matrix(mat['X'][0, 2]).A]
        # index = random.sample(range(train_x[0].shape[0]), 2100)
        for view in [0, 2]:
            x = train_x[view]
            X_list.append(x)
        y = np.squeeze(mat['Y']).astype('int')
        Y_list.append(y)

    elif data_name in ['NoisyMNIST']:
        data = sio.loadmat('./data/NoisyMNIST.mat')
        train = DatasetNoisyMNIST(data['X1'], data['X2'], data['trainLabel'])
        tune = DatasetNoisyMNIST(data['XV1'], data['XV2'], data['tuneLabel'])
        test = DatasetNoisyMNIST(data['XTe1'], data['XTe2'], data['testLabel'])
        X_list.append(np.concatenate([tune.images1, test.images1], axis=0))
        X_list.append(np.concatenate([tune.images2, test.images2], axis=0))
        Y_list.append(np.concatenate([np.squeeze(tune.labels[:, 0]), np.squeeze(test.labels[:, 0])]))

    elif data_name in ['Caltech101-20']:
        mat = sio.loadmat(os.path.join(main_dir, 'data', data_name + '.mat'))
        X = mat['X'][0]
        for view in [3, 4]:
            x = X[view]
            x = utils.normalize(x).astype('float32')
            X_list.append(x)
        y = np.squeeze(mat['Y']).astype('int')
        Y_list.append(y)

    elif data_name in ['Caltech101_7']:
        mat = sio.loadmat(os.path.join(main_dir, 'data', data_name + '.mat'))
        X = mat['fea'][0]
        for view in [3, 4]:
            x = X[view].T
            x = utils.normalize(x).astype('float32')
            X_list.append(x)
        y = np.squeeze(mat['gt']).astype('int')
        Y_list.append(y)

    elif data_name in ['Caltech101']:
        mat = sio.loadmat(os.path.join(main_dir, 'data', data_name + '.mat'))
        X = mat['X'][0]
        for view in [3, 4]:
            x = utils.normalize(X[view])
            x = x.astype('float32')
            X_list.append(x)
        y = np.squeeze(mat['Y']).astype('int')
        Y_list.append(y)

    elif data_name in ['BBC']:
        mat = sio.loadmat(os.path.join(main_dir, 'data', data_name + '.mat'))
        X = mat['X'][0]
        for view in [0, 2]:
            x = X[view]
            x = utils.normalize(x).astype('float32')
            X_list.append(x)
        y = np.squeeze(mat['Y']).astype('int')
        Y_list.append(y)

    elif data_name in ['Caltech20']:
        mat = sio.loadmat(os.path.join(main_dir, 'data', data_name + '.mat'))
        X = mat['data']
        for view in [0, 1]:
            x = X[view][0].T
            x = utils.normalize(x).astype('float32')
            X_list.append(x)
        y = np.squeeze(mat['truelabel'])[0].astype('int')
        y = np.squeeze(y)
        Y_list.append(y)
    elif data_name in ['Reuters_dim10']:
        mat = sio.loadmat(os.path.join(main_dir, 'data', data_name + '.mat'))
        x1 = utils.normalize_row(np.vstack((mat['x_train'][0], mat['x_test'][0]))).astype('float32')
        X_list.append(x1)
        x2 = utils.normalize_row(np.vstack((mat['x_train'][1], mat['x_test'][1]))).astype('float32')
        X_list.append(x2)
        y = np.squeeze(np.hstack((mat['y_train'], mat['y_test']))).astype('int')
        Y_list.append(y)
    elif data_name in ['Pascal']:
        mat = sio.loadmat(os.path.join(main_dir, 'data', data_name + '.mat'))
        x1 = mat['x1'].astype('float32')
        x2 = mat['x2'].astype('float32')
        X_list.append(x1)
        X_list.append(x2)
        y = np.squeeze(mat['label']).astype('int')
        Y_list.append(y)
    elif data_name in ['HandWritten']:
        mat = sio.loadmat(os.path.join(main_dir, 'data', data_name + '.mat'))
        x1 = mat['X'][0][0].astype('float32')
        x2 = mat['X'][0][2].astype('float32')
        X_list.append(utils.normalize(x1))
        X_list.append(utils.normalize(x2))
        y = np.squeeze(mat['Y']).astype('int')
        Y_list.append(y)
    elif data_name in ['WebKB']:
        mat = sio.loadmat(os.path.join(main_dir, 'data', data_name + '.mat'))
        x1 = mat['x1'].astype('float32')
        x2 = mat['x2'].astype('float32')
        X_list.append(utils.normalize(x1).astype('float32'))
        X_list.append(utils.normalize(x2).astype('float32'))
        y = np.squeeze(mat['y']).astype('int')
        Y_list.append(y)
    elif data_name in ['prokaryotic']:
        mat = sio.loadmat(os.path.join(main_dir, 'data', data_name + '.mat'))
        x1 = mat['gene_repert'].astype('float32')
        x2 = mat['text'].astype('float32')              # proteome_comp
        X_list.append(x1)
        X_list.append(x2)
        y = np.squeeze(mat['y']).astype('int')
        Y_list.append(y)

    # generate partial alignment tensor
    sample_num = dataset_info["num_sample"]
    aligned_num = int(sample_num * dataset_info["aligned_ratio"])
    target_array = np.append(np.ones(aligned_num), np.zeros(sample_num - aligned_num))
    np.random.shuffle(target_array)
    # target_array = np.outer(target_array, target_array) * np.eye(len(target_array))

    return X_list, Y_list, target_array


class DatasetNoisyMNIST(object):

    def __init__(self, images1, images2, labels, fake_data=False, one_hot=False,
                 dtype=np.float32):
        """Construct a DataSet.
        one_hot arg is used only if fake_data is true.  `dtype` can be either
        `uint8` to leave the input as `[0, 255]`, or `float32` to rescale into
        `[0, 1]`.
        """
        if dtype not in (np.uint8, np.float32):
            raise TypeError('Invalid image dtype %r, expected uint8 or float32' % dtype)

        if fake_data:
            self._num_examples = 10000
            self.one_hot = one_hot
        else:
            assert images1.shape[0] == labels.shape[0], (
                    'images1.shape: %s labels.shape: %s' % (images1.shape,
                                                            labels.shape))
            assert images2.shape[0] == labels.shape[0], (
                    'images2.shape: %s labels.shape: %s' % (images2.shape,
                                                            labels.shape))
            self._num_examples = images1.shape[0]

            if dtype == np.float32 and images1.dtype != np.float32:
                # Convert from [0, 255] -> [0.0, 1.0].
                print("type conversion view 1")
                images1 = images1.astype(np.float32)

            if dtype == np.float32 and images2.dtype != np.float32:
                print("type conversion view 2")
                images2 = images2.astype(np.float32)

        self._images1 = images1
        self._images2 = images2
        self._labels = labels
        self._epochs_completed = 0
        self._index_in_epoch = 0

    @property
    def images1(self):
        return self._images1

    @property
    def images2(self):
        return self._images2

    @property
    def labels(self):
        return self._labels

    @property
    def num_examples(self):
        return self._num_examples

    @property
    def epochs_completed(self):
        return self._epochs_completed

    def next_batch(self, batch_size, fake_data=False):
        """Return the next `batch_size` examples from this data set."""
        if fake_data:
            fake_image = [1] * 784
            if self.one_hot:
                fake_label = [1] + [0] * 9
            else:
                fake_label = 0
            return [fake_image for _ in range(batch_size)], [fake_image for _ in range(batch_size)], \
                [fake_label for _ in range(batch_size)]

        start = self._index_in_epoch
        self._index_in_epoch += batch_size
        if self._index_in_epoch > self._num_examples:
            # Finished epoch
            self._epochs_completed += 1
            # Shuffle the data
            perm = np.arange(self._num_examples)
            np.random.shuffle(perm)
            self._images1 = self._images1[perm]
            self._images2 = self._images2[perm]
            self._labels = self._labels[perm]
            # Start next epoch
            start = 0
            self._index_in_epoch = batch_size
            assert batch_size <= self._num_examples

        end = self._index_in_epoch
        return self._images1[start:end], self._images2[start:end], self._labels[start:end]


class TrainDataset(torch.utils.data.Dataset):
    def __init__(self, X_list, aligned):
        self.X_list = X_list
        self.view_size = len(X_list)
        self.aligned = aligned

    def __getitem__(self, index):
        current_x_list = []
        for view in range(self.view_size):
            current_x = self.X_list[view][index]
            current_x_list.append(current_x)

        # # permutation
        # P_index = random.sample(range(len(index)), len(index))
        # P = np.eye(len(index)).astype('float32')
        # P = P[:, P_index]
        # current_x_list[1] = current_x_list[1][P_index]
        return current_x_list, self.aligned[index], index

    def __len__(self):
        # return the total size of data
        return self.X_list[0].shape[0]


class DataSampler(object):
    """Custom Sampler is required. This sampler prepares batch by passing list of
    data indices instead of running over individual index as in pytorch sampler"""

    def __init__(self, pairs, shuffle=False, batch_size=1, drop_last=False):
        if shuffle:
            self.sampler = RandomSampler(pairs)
        else:
            self.sampler = SequentialSampler(pairs)
        self.batch_size = batch_size
        self.drop_last = drop_last

    def __iter__(self):
        batch = []
        for idx in self.sampler:
            batch.append(idx)
            if len(batch) == self.batch_size:
                batch = [batch]
                yield batch
                batch = []
        if len(batch) > 0 and not self.drop_last:
            batch = [batch]
            yield batch

    def __len__(self):
        if self.drop_last:
            return len(self.sampler) // self.batch_size
        else:
            return (len(self.sampler) + self.batch_size - 1) // self.batch_size
